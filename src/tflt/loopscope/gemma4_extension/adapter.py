"""Gemma 4 cache-first loops, bound to the unmodified Transformers 5.11.0 path.

Native layer calls supply per-layer embeddings, masks, and position arguments.
Transactions restore both token-history caches and the current-forward shared
KV mapping. These are distinct state objects in Gemma 4.
"""
from contextlib import contextmanager


def _clone(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone(x) for x in value)
    return value


class WindowSnapshot:
    """Snapshot only affected native cache layers and the shared KV mapping."""
    def __init__(self, cache, indices, shared):
        from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

        self.cache, self.shared = cache, shared
        self.length = len(cache.layers) if cache is not None else 0
        self.layers = {}
        if cache is not None:
            if cache.offloading:
                raise ValueError("offloaded caches are outside this local adapter binding")
            for i in indices:
                if i < self.length:
                    layer = cache.layers[i]
                    if type(layer) not in (DynamicLayer, DynamicSlidingWindowLayer):
                        raise TypeError("only native dynamic full/sliding cache is bound")
                    # Besides KV, includes cumulative_length, initialization,
                    # dtype/device and sliding-window tensor after lazy init.
                    self.layers[i] = {key: _clone(value) for key, value in vars(layer).items()}
        self.shared_state = {key: _clone(value) for key, value in shared.items()} if shared is not None else None

    def restore(self):
        if self.cache is not None:
            # Unified num_kv_shared_layers=0 uses native lazy full caches in
            # 5.11.0. A virtual prefill must remove newly appended layer slots.
            del self.cache.layers[self.length:]
            for i, state in self.layers.items():
                layer = self.cache.layers[i]
                vars(layer).clear()
                vars(layer).update({key: _clone(value) for key, value in state.items()})
        if self.shared is not None:
            self.shared.clear()
            self.shared.update({key: _clone(value) for key, value in self.shared_state.items()})


@contextmanager
def temporary_window_state(cache, indices, shared):
    snapshot = WindowSnapshot(cache, indices, shared)
    try:
        yield
    finally:
        snapshot.restore()


class GemmaWindowAdapter:
    """Inference-only width-four Euler loop preserving native physical routes.

    K and step here are explicit engineering fixture values; an outcome matrix
    requires a later authorization. The module does not implement spectral arms.
    """
    def __init__(self, model, start, *, k=2, step=0.5):
        import math
        import transformers

        if transformers.__version__ != "5.11.0":
            raise RuntimeError("Gemma extension is bound to transformers==5.11.0")
        name = type(model).__name__
        if name in ("Gemma4ForCausalLM", "Gemma4UnifiedForCausalLM"):
            decoder = model.model
        elif name in ("Gemma4ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration"):
            decoder = model.model.language_model
        else:
            raise TypeError("unsupported Gemma 4 model layout: " + name)
        if decoder.config._attn_implementation != "eager":
            raise ValueError("only frozen eager text attention is authorized")
        if not 0 <= start <= len(decoder.layers) - 4:
            raise ValueError("width-four window is outside the decoder")
        if type(k) is not int or k < 1 or not math.isfinite(step) or step <= 0:
            raise ValueError("positive integer k and finite positive step required")
        self.model, self.layers = model, decoder.layers
        self.start, self.end, self.k, self.step = start, start + 4, k, step
        self.handles, self.active, self.replaying = [], None, False
        self.last_counts = None

    def _before(self, index, module, args, kwargs):
        if self.replaying:
            return
        if index == self.start:
            if self.active is not None:
                raise RuntimeError("unfinished Gemma window traversal")
            x = args[0] if args else kwargs["hidden_states"]
            self.active = {
                "input": x, "routes": {},
                "snapshot": WindowSnapshot(kwargs.get("past_key_values"),
                    range(self.start, self.end), kwargs.get("shared_kv_states")),
            }
        if self.active is None:
            raise RuntimeError("window did not enter at its first layer")
        # E4B's second positional argument is the original physical-layer PLE.
        self.active["routes"][index] = (args[1:] if args else (), dict(kwargs))

    def _run(self, x):
        for i in range(self.start, self.end):
            tail, kwargs = self.active["routes"][i]
            kwargs = dict(kwargs)
            kwargs.pop("hidden_states", None)
            x = self.layers[i](x, *tail, **kwargs)
        return x

    def _after(self, module, args, kwargs, output):
        if self.replaying or output is None:
            return output
        snapshot = self.active["snapshot"]
        x0 = self.active["input"]
        self.replaying = True
        try:
            x = output if self.k == 1 and self.step == 1 else x0 + self.step * (output - x0)
            snapshot.restore()
            for _ in range(1, self.k):
                y = self._run(x)
                snapshot.restore()
                x = x + self.step * (y - x)
            # Commit from native entry exactly once. Keep the committed shared
            # KV mapping for consumers outside this window later in the forward.
            self._run(x0)
            self.last_counts = {"virtual_passes": self.k, "stash_passes": 1}
            return x
        except BaseException:
            snapshot.restore()
            raise
        finally:
            self.active, self.replaying = None, False

    def _finish(self, module, args, output):
        if self.active is not None:
            self.active["snapshot"].restore()
            self.active, self.replaying = None, False

    def __enter__(self):
        if self.model.training or self.handles:
            raise RuntimeError("requires eval model and an uninstalled adapter")
        for index in range(self.start, self.end):
            def before(module, args, kwargs, index=index):
                return self._before(index, module, args, kwargs)
            self.handles.append(self.layers[index].register_forward_pre_hook(before, with_kwargs=True))
        self.handles.append(self.layers[self.end - 1].register_forward_hook(self._after, with_kwargs=True))
        self.handles.append(self.model.register_forward_hook(self._finish, always_call=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self._finish(None, None, None)
