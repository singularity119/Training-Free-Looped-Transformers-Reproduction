"""Actual random Qwen3.5 CPU fixtures, no checkpoint downloads."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.3.0":
    pytest.skip("requires isolated Phase13-2 transformers==5.3.0", allow_module_level=True)

from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
from tflt.loopscope.phase13_2.adapter import (
    CACHE_FIELDS, HybridWindowAdapter, WindowCacheSnapshot, temporary_cache_state,
)


@pytest.fixture
def model():
    torch.manual_seed(13)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, max_position_embeddings=256,
        layer_types=["linear_attention"] * 3 + ["full_attention"]
                    + ["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
    )
    config._attn_implementation = "eager"
    return Qwen3_5ForCausalLM(config).eval()


def assert_cache_equal(a, b, indices=range(8)):
    for name in CACHE_FIELDS:
        for index in indices:
            x, y = getattr(a, name)[index], getattr(b, name)[index]
            assert (x is None) == (y is None)
            if x is not None:
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("start", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_k1_native_multitoken_and_hook_removal(model, start, dtype):
    model = model.to(dtype)
    ids = torch.tensor([[5, 9, 11, 7, 6]])
    native_cache, loop_cache = Qwen3_5DynamicCache(model.config), Qwen3_5DynamicCache(model.config)
    baseline = model(ids, past_key_values=native_cache, use_cache=True).logits
    with HybridWindowAdapter(model, start, k=1, step=1.0) as adapter:
        actual = model(ids, past_key_values=loop_cache, use_cache=True).logits
        torch.testing.assert_close(actual, baseline, rtol=1e-5, atol=1e-6)
        assert_cache_equal(native_cache, loop_cache)
        for token in (3, 8, 2):
            # Compute reference with the adapter temporarily absent from its hooks.
            adapter.replaying = True
            expected = model(torch.tensor([[token]]), past_key_values=native_cache, use_cache=True).logits
            adapter.replaying = False
            actual = model(torch.tensor([[token]]), past_key_values=loop_cache, use_cache=True).logits
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            assert_cache_equal(native_cache, loop_cache)
        assert adapter.last_counts == {"virtual_passes": 1, "stash_passes": 1}
    assert not adapter.handles and adapter.active is None
    restored = model(ids, use_cache=False).logits
    torch.testing.assert_close(restored, baseline, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("start", [0, 1, 2, 3])
@torch.no_grad()
def test_k2_window_cache_is_native_stash_and_fresh_questions(model, start):
    ids = torch.tensor([[5, 9, 11, 7, 6]])
    native_cache, loop_cache = Qwen3_5DynamicCache(model.config), Qwen3_5DynamicCache(model.config)
    model(ids, past_key_values=native_cache, use_cache=True)
    with HybridWindowAdapter(model, start, k=2, step=0.5) as adapter:
        first = model(ids, past_key_values=loop_cache, use_cache=True).logits
        assert_cache_equal(native_cache, loop_cache, range(start, start + 4))
        assert loop_cache.get_seq_length() == ids.shape[1]
        assert loop_cache.has_previous_state
        for token in (3, 8, 2):
            before = loop_cache.get_seq_length()
            model(torch.tensor([[token]]), past_key_values=loop_cache, use_cache=True)
            assert loop_cache.get_seq_length() == before + 1
            assert adapter.active is None
        fresh = model(ids, past_key_values=Qwen3_5DynamicCache(model.config), use_cache=True).logits
        torch.testing.assert_close(first, fresh, rtol=0, atol=0)
        assert adapter.last_counts == {"virtual_passes": 2, "stash_passes": 1}


@torch.no_grad()
def test_transaction_restores_real_inplace_state_and_flags(model):
    cache = Qwen3_5DynamicCache(model.config)
    assert not cache.has_previous_state
    with temporary_cache_state(cache, range(8)):
        model(torch.tensor([[1, 2, 3]]), past_key_values=cache, use_cache=True)
        assert cache.has_previous_state and cache.get_seq_length() == 3
    assert not cache.has_previous_state and cache.get_seq_length() == 0
    model(torch.tensor([[1, 2, 3]]), past_key_values=cache, use_cache=True)
    snapshot = WindowCacheSnapshot(cache, range(8))
    with temporary_cache_state(cache, range(8)):
        a = model(torch.tensor([[4]]), past_key_values=cache, use_cache=True).logits
    for name, entries in snapshot.state.items():
        for i, expected in entries.items():
            actual = getattr(cache, name)[i]
            if expected is not None:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    b = model(torch.tensor([[4]]), past_key_values=cache, use_cache=True).logits
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.no_grad()
def test_native_cached_path_matches_full_sequence(model):
    ids = torch.tensor([[5, 9, 11, 7]])
    full = model(ids, use_cache=False).logits
    cache = Qwen3_5DynamicCache(model.config)
    parts = []
    for index in range(ids.shape[1]):
        parts.append(model(ids[:, index:index + 1], past_key_values=cache, use_cache=True).logits)
    torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-4, atol=1e-5)
