"""Real tiny Qwen3.5: both formal window phases, K3 and cache-first stash."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.3.0":
    pytest.skip("requires isolated transformers==5.3.0", allow_module_level=True)

from test_phase13_2_adapter import model, assert_cache_equal
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
from tflt.loopscope.phase13_2.spectral import (
    SpectralWindowAdapter, make_runtime, generation_forward_context,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_new_bridge_k1_is_native_identity(model, dtype):
    model = model.to(dtype)
    ids = torch.tensor([[5, 9, 11, 7, 6]])
    native, actual = Qwen3_5DynamicCache(model.config), Qwen3_5DynamicCache(model.config)
    expected = model(ids, past_key_values=native, use_cache=True).logits
    with SpectralWindowAdapter(model, 3, {"policy": "loop", "k": 1}):
        result = model(ids, past_key_values=actual, use_cache=True).logits
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert_cache_equal(native, actual)


@pytest.mark.parametrize("start", [1, 3])
@pytest.mark.parametrize("policy", ["loop", "fixed_t0", "current_t"])
@torch.no_grad()
def test_k3_stash_decode_and_question_reset(model, start, policy):
    cell = {"group_id": "test", "k": 3, "policy": policy, "strength": .5}
    ids = torch.tensor([[5, 9, 11, 7, 6]])
    runtime = make_runtime(cell)
    native = Qwen3_5DynamicCache(model.config)
    model(ids, past_key_values=native, use_cache=True)
    first = None
    for q in range(2):
        cache = Qwen3_5DynamicCache(model.config)
        with SpectralWindowAdapter(model, start, cell, runtime) as adapter, \
                generation_forward_context(model, runtime, str(q), ids[0].tolist(), special_ids=[6]) as lifecycle:
            actual = model(ids, past_key_values=cache, use_cache=True).logits
            assert_cache_equal(native, cache, range(start, start + 4))
            if first is None:
                first = actual
            else:
                torch.testing.assert_close(actual, first, atol=0, rtol=0)
            for token in (3, 8):
                model(torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            assert lifecycle["prefill_count"] == 1 and lifecycle["decode_count"] == 2
            assert adapter.last_counts == {"virtual_passes": 3, "stash_passes": 1}
            assert adapter.active is None
        if runtime:
            assert runtime.summary()["bank_released"]
            assert runtime.summary()["decode_refits"] == 0
