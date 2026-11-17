"""Phase13-2 hybrid-cache bridge to the unchanged historical spectral operators.

The old Phase11/13 operators own fitting, normalization and target-row rules.
Only the window transaction is new: each virtual pass starts from the same
hybrid cache history, followed by exactly one untransformed native stash.
"""
from contextlib import contextmanager

from .adapter import HybridWindowAdapter
from ..phase11_adapter import generation_forward_context, generation_token_metadata
from ..phase11_runtime import Phase11Runtime, validate_calls
from ..phase13_runtime import Phase13Runtime


class BoundedSpectralRuntime(Phase11Runtime):
    """Keep the historical operator while aggregating per-forward diagnostics."""

    def __init__(self, policy, k, strength):
        super().__init__(policy, k, strength)
        self.counts = {}

    @contextmanager
    def question(self, *args, **kwargs):
        self.counts = {"prefill": 0, "decode": 0, "fit_count": 0,
                       "decode_refits": 0, "callback_count": 0}
        self.calls.clear()
        self.context_summaries.clear()
        with super().question(*args, **kwargs):
            yield self

    @contextmanager
    def forward_context(self, kind, sequence_length):
        with super().forward_context(kind, sequence_length):
            yield self
        validate_calls(self)
        self.counts[kind] += 1
        self.counts["callback_count"] += len(self.calls)
        fitted = sum(c["direction_fit_t"] is not None for c in self.calls)
        self.counts["fit_count"] += fitted
        if kind == "decode":
            self.counts["decode_refits"] += fitted
        self.calls.clear()
        self.context_summaries.clear()

    def summary(self):
        result = super().summary()
        result.update(self.counts, bank_released=not self.directions)
        return result


def make_runtime(cell):
    """Exact old manifest dispatch; A/B retain their own current-t banks."""
    policy = cell["policy"]
    if policy in ("native", "loop"):
        return None
    if policy in ("fixed_t0", "current_t"):
        return BoundedSpectralRuntime(policy, cell["k"], cell["strength"])
    expected = {"A": "gap_limited", "B": "joint_head",
                "B-MN": "own_counterfactual_matched_norm"}
    group = cell["group_id"]
    if expected.get(group) != policy or cell["k"] != 2:
        raise ValueError("unrecognized historical spectral configuration")
    if group == "A" and cell.get("lambda0") != 0.5:
        raise ValueError("historical A requires lambda0=0.5")
    if group in ("B", "B-MN") and cell.get("gamma") != 1:
        raise ValueError("historical B/B-MN requires gamma=1")
    return Phase13Runtime(group, detailed=False)


class SpectralWindowAdapter(HybridWindowAdapter):
    """Euler h=1/K with a callback on raw residuals, never on native stash.

    Call inside ``generation_forward_context`` so the callback receives one
    question, one prefill, and only cached one-token decode forwards.
    """

    def __init__(self, model, start, cell, runtime=None):
        if cell["policy"] == "native":
            raise ValueError("Native must run without a window adapter")
        k = cell["k"]
        if k not in (1, 2, 3):
            raise ValueError("only K1 identity control and K2/K3 are supported")
        if (cell["policy"] == "loop") != (runtime is None):
            raise ValueError("spectral cells require their explicit runtime")
        if runtime is not None and runtime.k != k:
            raise ValueError("callback K differs from window K")
        super().__init__(model, start, width=4, k=k, step=1.0 / k)
        self.runtime = runtime

    def _after(self, module, args, kwargs, output):
        if self.replaying or output is None:
            return output
        state = self.active
        if len(state["routes"]) != self.end - self.start:
            raise RuntimeError("incomplete native window routes")
        x0, snapshot = state["input"], state["snapshot"]
        self.replaying = True
        try:
            x, y = x0, output
            for t in range(self.k):
                if t:
                    y = self._run(x)
                snapshot.restore()
                if self.k == 1 and self.runtime is None:
                    x = y
                else:
                    delta = y - x
                    if self.runtime is not None:
                        delta = self.runtime(delta, t)
                    x = x + self.step * delta
            self._run(x0)
            self.last_counts = {"virtual_passes": self.k, "stash_passes": 1}
            return x
        except BaseException:
            snapshot.restore()
            raise
        finally:
            self.active = None
            self.replaying = False
