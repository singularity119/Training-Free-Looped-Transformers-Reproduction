"""Qwen3.5 v5.3.0 native-route window adapter and cache-first transactions.

The first traversal is native, so every layer supplies its own mask/rotary
arguments. Later virtual traversals reuse those arguments, never another
attention type's mask. This module does not implement or alter spectral rules.
"""
from contextlib import contextmanager


CACHE_FIELDS = ("key_cache", "value_cache", "conv_states", "recurrent_states")


class WindowCacheSnapshot:
    """Clone all mutable state of selected v5.3.0 Qwen3_5DynamicCache layers.

    has_previous_state and get_seq_length are derived from these arrays in the
    pinned implementation. No crop-only rollback or new logical counter is used.
    """

    def __init__(self, cache, indices):
        self.cache = cache
        self.indices = tuple(indices)
        self.state = {}
        if cache is not None:
            if type(cache).__name__ != "Qwen3_5DynamicCache":
                raise TypeError("requires pinned Qwen3_5DynamicCache")
            for name in CACHE_FIELDS:
                values = getattr(cache, name)
                self.state[name] = {
                    i: None if values[i] is None else values[i].clone()
                    for i in self.indices
                }

    def restore(self):
        if self.cache is not None:
            for name, values in self.state.items():
                target = getattr(self.cache, name)
                for i, value in values.items():
                    # Every operator receives fresh state: kernels update in place.
                    target[i] = None if value is None else value.clone()


def resolve_text_modules(model):
    """Explicit supported text-only and conditional-generation model layouts."""
    import transformers

    if transformers.__version__ != "5.3.0":
        raise RuntimeError("Phase13-2 adapter is bound to transformers==5.3.0")
    name = type(model).__name__
    if name == "Qwen3_5ForCausalLM":
        decoder = model.model
    elif name == "Qwen3_5ForConditionalGeneration":
        decoder = model.model.language_model
    else:
        raise TypeError("unsupported Qwen3.5 loader class: " + name)
    return decoder, decoder.layers, decoder.norm, model.lm_head


class HybridWindowAdapter:
    """Scoped damped-Euler block loop with cache-first semantics.

    k/step are explicit engineering parameters, not a frozen outcome matrix.
    Context installation/removal leaves the original module hierarchy intact.
    Batch and hidden shapes remain native. Inference only, no training support.
    """

    def __init__(self, model, start, width=4, k=2, step=0.5):
        import math

        self.model = model
        self.decoder, self.layers, self.norm, self.head = resolve_text_modules(model)
        if width != 4 or not 0 <= start <= len(self.layers) - width:
            raise ValueError("a valid width-four window is required")
        if type(k) is not int or k < 1 or not math.isfinite(step) or step <= 0:
            raise ValueError("positive k and finite positive step required")
        self.start, self.end, self.k, self.step = start, start + width, k, step
        self.handles = []
        self.active = None
        self.replaying = False
        self.last_counts = None

    def _before(self, index, module, args, kwargs):
        if self.replaying:
            return
        if index == self.start:
            if self.active is not None:
                raise RuntimeError("unfinished window traversal")
            cache = kwargs.get("past_key_values")
            x = args[0] if args else kwargs["hidden_states"]
            self.active = {
                "input": x, "routes": {},
                "snapshot": WindowCacheSnapshot(cache, range(self.start, self.end)),
            }
        if self.active is None:
            raise RuntimeError("window traversal did not enter at start")
        self.active["routes"][index] = (args[1:] if args else (), dict(kwargs))

    def _run(self, x):
        for index in range(self.start, self.end):
            tail, route = self.active["routes"][index]
            route = dict(route)
            route.pop("hidden_states", None)
            x = self.layers[index](x, *tail, **route)
        return x

    def _after(self, module, args, kwargs, output):
        if self.replaying or output is None:
            return output
        state = self.active
        if len(state["routes"]) != self.end - self.start:
            raise RuntimeError("incomplete native window routes")
        x0 = state["input"]
        snapshot = state["snapshot"]
        self.replaying = True
        try:
            # K1/step1 is the native identity control. In BF16, subtracting
            # and adding x0 is not an identity and perturbs downstream logits.
            x = output if self.k == 1 and self.step == 1.0 else x0 + self.step * (output - x0)
            snapshot.restore()
            for _ in range(1, self.k):
                y = self._run(x)
                snapshot.restore()
                x = x + self.step * (y - x)
            # One committed native stash from the unchanged window entry.
            self._run(x0)
            self.last_counts = {"virtual_passes": self.k, "stash_passes": 1}
            return x
        except BaseException:
            snapshot.restore()
            raise
        finally:
            self.active = None
            self.replaying = False

    def _finish(self, module, args, output):
        # always_call also clears transaction state after a failing native layer.
        if self.active is not None:
            self.active["snapshot"].restore()
            self.active = None
            self.replaying = False

    def __enter__(self):
        if self.handles:
            raise RuntimeError("adapter is already installed")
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
        if self.active is not None:
            self.active["snapshot"].restore()
        self.active = None
        self.replaying = False


@contextmanager
def temporary_cache_state(cache, indices):
    """Expose the same transaction primitive for the targeted CPU verifier."""
    snapshot = WindowCacheSnapshot(cache, indices)
    try:
        yield
    finally:
        snapshot.restore()
