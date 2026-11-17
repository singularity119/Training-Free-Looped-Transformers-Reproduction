"""Targeted historical-operator and mixed-cache bridge checks."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from tflt.loopscope.phase13_2.spectral import (
    BoundedSpectralRuntime, SpectralWindowAdapter, make_runtime,
    generation_forward_context,
)
from tflt.loopscope.phase11_runtime import Phase11Runtime
from tflt.loopscope.phase13_runtime import Phase13Runtime


def historical_cells():
    path = Path(__file__).parents[1] / ".planning/phase13/mmlupro10_20261110/formal1_20261110024825/package/plan_manifest.json"
    return json.loads(path.read_text())["groups"]


@pytest.mark.parametrize("cell", historical_cells(), ids=lambda c: c["group_id"])
def test_exact_historical_operator_and_frozen_decode_bank(cell):
    runtime = make_runtime(cell)
    if cell["policy"] in ("native", "loop"):
        assert runtime is None
        return
    reference = (Phase11Runtime(cell["policy"], cell["k"], cell["strength"])
                 if cell["policy"] in ("fixed_t0", "current_t")
                 else Phase13Runtime(cell["group_id"]))
    torch.manual_seed(51)
    inputs = {kind: [torch.randn(1, length, 8).to(torch.bfloat16) for _ in range(cell["k"])]
              for kind, length in (("prefill", 5), ("decode", 1))}
    for question in range(2):
        with runtime.question(str(question), 3, [0, 2, 3], [1, 99, 2, 3, 99]), \
                reference.question(str(question), 3, [0, 2, 3], [1, 99, 2, 3, 99]):
            for kind, length in (("prefill", 5), ("decode", 1), ("decode", 1)):
                with runtime.forward_context(kind, length), reference.forward_context(kind, length):
                    for t, delta in enumerate(inputs[kind]):
                        actual, expected = runtime(delta, t), reference(delta, t)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        if kind == "prefill":
                            torch.testing.assert_close(actual[:, [0, 1, 2, 4]], delta[:, [0, 1, 2, 4]], rtol=0, atol=0)
                            if cell["policy"] == "fixed_t0" and t == 0:
                                torch.testing.assert_close(actual, delta, rtol=0, atol=0)
        summary = runtime.summary()
        assert summary["decode_refits"] == 0
        assert summary["bank_released"]
        if isinstance(runtime, BoundedSpectralRuntime):
            assert summary["fit_count"] == (1 if cell["policy"] == "fixed_t0" else cell["k"])
            assert summary["callback_count"] == cell["k"] * 3
            assert not runtime.calls


def test_callback_failure_restores_cache():
    class Snapshot:
        restores = 0
        def restore(self):
            self.restores += 1
    adapter = object.__new__(SpectralWindowAdapter)
    adapter.start, adapter.end, adapter.k, adapter.step = 0, 4, 2, .5
    adapter.replaying = False
    snapshot = Snapshot()
    adapter.active = {"input": 1., "routes": dict.fromkeys(range(4)), "snapshot": snapshot}
    def fail(delta, t):
        raise RuntimeError("callback failure")
    adapter.runtime = fail
    with pytest.raises(RuntimeError, match="callback failure"):
        adapter._after(None, (), {}, 2.)
    assert snapshot.restores == 2
    assert adapter.active is None and not adapter.replaying


def test_k3_euler_and_exactly_one_untransformed_stash():
    class Snapshot:
        restores = 0
        def restore(self):
            self.restores += 1
    adapter = object.__new__(SpectralWindowAdapter)
    adapter.start, adapter.end, adapter.k, adapter.step = 0, 4, 3, 1 / 3
    adapter.replaying = False
    snapshot = Snapshot()
    adapter.active = {"input": 1., "routes": dict.fromkeys(range(4)), "snapshot": snapshot}
    calls, transforms = [], []
    def operator(x):
        calls.append(x)
        return 2 * x
    def callback(delta, t):
        transforms.append(t)
        return delta * .5
    adapter._run, adapter.runtime = operator, callback
    result = adapter._after(None, (), {}, 2.)
    assert result == pytest.approx((1 + 1 / 6) ** 3)
    assert transforms == [0, 1, 2]
    assert len(calls) == 3 and calls[-1] == 1.
    assert snapshot.restores == 3
    assert adapter.last_counts == {"virtual_passes": 3, "stash_passes": 1}
