"""Real small random models: native cache and shared-KV normal paths."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.11.0":
    pytest.skip("requires isolated Gemma Transformers 5.11.0", allow_module_level=True)

from tflt.loopscope.gemma4_extension.adapter import GemmaWindowAdapter, WindowSnapshot


def make_model(kind):
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig
    torch.manual_seed(1911)
    common = dict(vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=12, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, global_head_dim=16, sliding_window=4,
        max_position_embeddings=256, final_logit_softcapping=30.0,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 2)
    if kind == "e4b":
        config = Gemma4TextConfig(**common, num_kv_shared_layers=6,
            vocab_size_per_layer_input=64, hidden_size_per_layer_input=4)
        cls = Gemma4ForCausalLM
    else:
        config = Gemma4UnifiedTextConfig(**common, num_kv_shared_layers=0,
            num_global_key_value_heads=1, attention_k_eq_v=True)
        cls = Gemma4UnifiedForCausalLM
    config._attn_implementation = "eager"
    return cls(config).eval()


def assert_cache_equal(a, b, indices=None):
    if indices is None:
        assert len(a.layers) == len(b.layers)
        indices = range(len(a.layers))
    for i in indices:
        x, y = a.layers[i], b.layers[i]
        assert type(x) is type(y)
        assert x.get_seq_length() == y.get_seq_length()
        assert x.is_initialized == y.is_initialized
        for field in ("keys", "values"):
            torch.testing.assert_close(getattr(x, field), getattr(y, field), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("kind,start", [("e4b", 1), ("e4b", 3), ("e4b", 4),
                                        ("e4b", 5), ("e4b", 6), ("12b", 3)])
@torch.no_grad()
def test_k1_native_sliding_crossing_and_hook_restore(kind, start):
    model = make_model(kind)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])  # longer than fixture sliding window
    native = model(input_ids=ids, use_cache=True, return_shared_kv_states=True)
    with GemmaWindowAdapter(model, start, k=1, step=1) as adapter:
        actual = model(input_ids=ids, use_cache=True, return_shared_kv_states=True)
        torch.testing.assert_close(actual.logits, native.logits, rtol=2e-5, atol=2e-6)
        assert_cache_equal(actual.past_key_values, native.past_key_values)
        for token in (9, 10, 11):
            adapter.replaying = True
            native = model(input_ids=ids.new_tensor([[token]]), use_cache=True,
                past_key_values=native.past_key_values, return_shared_kv_states=True)
            adapter.replaying = False
            actual = model(input_ids=ids.new_tensor([[token]]), use_cache=True,
                past_key_values=actual.past_key_values, return_shared_kv_states=True)
            torch.testing.assert_close(actual.logits, native.logits, rtol=2e-5, atol=2e-6)
            assert_cache_equal(actual.past_key_values, native.past_key_values)
        assert adapter.last_counts == {"virtual_passes": 1, "stash_passes": 1}
    assert not adapter.handles and adapter.active is None
    again = model(input_ids=ids, use_cache=False).logits
    expected = model(input_ids=ids, use_cache=True).logits
    torch.testing.assert_close(again, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("kind,start", [("e4b", 3), ("e4b", 5), ("e4b", 6), ("12b", 3)])
@torch.no_grad()
def test_k2_stash_and_outside_shared_consumers(kind, start):
    model = make_model(kind)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    native = model(input_ids=ids, use_cache=True, return_shared_kv_states=True)
    committed_seen = []
    handle = None
    if kind == "e4b":
        def observe(module, args, kwargs):
            committed_seen.append({key: tuple(t.clone() for t in pair)
                                   for key, pair in kwargs["shared_kv_states"].items()})
        # This is outside every tested window, proving downstream consumers see
        # the committed first pass rather than the final virtual pass.
        handle = model.model.layers[11].register_forward_pre_hook(observe, with_kwargs=True)
    try:
        with GemmaWindowAdapter(model, start, k=2, step=.5) as adapter:
            actual = model(input_ids=ids, use_cache=True, return_shared_kv_states=True)
            indices = range(start, min(start + 4, len(native.past_key_values.layers)))
            assert_cache_equal(actual.past_key_values, native.past_key_values, indices)
            if kind == "e4b":
                for key, pair in native.shared_kv_states.items():
                    for a, b in zip(committed_seen[-1][key], pair):
                        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
                assert actual.past_key_values.layers[4].keys.shape[-2] == 3
                assert committed_seen[-1]["sliding_attention"][0].shape[-2] == 6
            else:
                # Pinned upstream zero-sharing slice bug retains full KV even
                # for locally masked layers; do not assume native truncation.
                assert actual.past_key_values.layers[0].keys.shape[-2] == 6
                assert actual.past_key_values.layers[5].keys.shape[1:] == (1, 6, 16)
            for token in (9, 10):
                before = actual.past_key_values.get_seq_length()
                actual = model(input_ids=ids.new_tensor([[token]]), use_cache=True,
                    past_key_values=actual.past_key_values)
                assert actual.past_key_values.get_seq_length() == before + 1
            assert adapter.last_counts == {"virtual_passes": 2, "stash_passes": 1}
    finally:
        if handle is not None:
            handle.remove()


@torch.no_grad()
def test_sliding_and_lazy_state_rollback():
    from collections import UserDict
    from transformers.cache_utils import DynamicCache
    for kind in ("e4b", "12b"):
        model = make_model(kind)
        cache, shared = DynamicCache(config=model.config), UserDict()
        original_length = len(cache.layers)
        snap = WindowSnapshot(cache, range(12), shared)
        model(input_ids=torch.tensor([[3, 4, 5, 6, 7]]), past_key_values=cache,
              shared_kv_states=shared, use_cache=True)
        assert cache.get_seq_length() == 5
        snap.restore()
        assert len(cache.layers) == original_length and cache.get_seq_length() == 0
        assert not shared
        assert all(not layer.is_initialized for layer in cache.layers)
