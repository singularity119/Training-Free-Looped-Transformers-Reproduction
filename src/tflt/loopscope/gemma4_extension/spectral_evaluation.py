"""Gemma native cache/PLE routes with the frozen Phase13-2 spectral math.

Use one ``generation_forward_context`` per question. It owns the prefill
direction banks and their same-t reuse during cached single-token decode.
Native bypasses this adapter; LoopK2/LoopK3 use it with ``runtime=None``.
"""
from .adapter import GemmaWindowAdapter
from ..phase13_2.spectral import (
    SpectralWindowAdapter,
    make_runtime,
    generation_forward_context,
    generation_token_metadata,
)


class GemmaSpectralWindowAdapter(GemmaWindowAdapter):
    """Width-four Euler h=1/K, transforming only virtual raw residuals.

    The shared Phase13-2 transaction invokes the unchanged historical operator
    at each t, restores the Gemma snapshot before each pass, then commits one
    untransformed native stash from x0. GemmaWindowAdapter supplies physical
    layer PLE, masks, positions, dynamic caches and shared-KV routing.
    """

    def __init__(self, model, start, cell, runtime=None):
        if cell["policy"] == "native":
            raise ValueError("Native must run without a window adapter")
        k = cell["k"]
        if type(k) is not int or k not in (1, 2, 3):
            raise ValueError("only K1 identity control and K2/K3 are supported")
        if (cell["policy"] == "loop") != (runtime is None):
            raise ValueError("spectral cells require their explicit runtime")
        if runtime is not None and runtime.k != k:
            raise ValueError("callback K differs from window K")
        super().__init__(model, start, k=k, step=1.0 / k)
        self.runtime = runtime

    # Keep the exact transaction shared with Qwen3.5; no spectral math or
    # callback scheduling is reimplemented for this model family.
    _after = SpectralWindowAdapter._after
