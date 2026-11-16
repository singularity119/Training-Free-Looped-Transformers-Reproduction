"""Small random pinned Qwen3.5 checks; no checkpoint or data downloads."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.3.0":
    pytest.skip("requires isolated transformers==5.3.0", allow_module_level=True)

from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from tflt.loopscope.phase13_2.adapter import HybridWindowAdapter
from tflt.loopscope.phase13_2.preflight_cache import run_cache_checks


@pytest.fixture
def model():
    torch.manual_seed(13)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=20, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, max_position_embeddings=256,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
    )
    config._attn_implementation = "eager"
    return Qwen3_5ForCausalLM(config).eval()


def test_four_phase_prefill_and_continuous_decode(model):
    ids = torch.tensor([[5, 9, 11, 7, 6]])
    evidence = run_cache_checks(model, ids, torch.ones_like(ids), [3, 8],
                                atol=1e-6, rtol=1e-5)
    assert len(evidence["checks"]) == 8
    for check in evidence["checks"]:
        assert [row["cache_length"] for row in check["steps"]] == [5, 6, 7]
        assert all(row["has_previous_state"] for row in check["steps"])
        assert all(row["native_argmax_agreement"] for row in check["steps"]
                   if check["k"] == 1)
        assert all(max(row["first_pass_cache_max_abs_error"].values()) == 0
                   for row in check["steps"])
    json.dumps(evidence, allow_nan=False)
    assert not model._forward_hooks
    assert all(not layer._forward_hooks and not layer._forward_pre_hooks
               for layer in model.model.layers)


def test_oracle_detects_bad_stash_and_removes_hooks(model, monkeypatch):
    original = HybridWindowAdapter._after

    def corrupt_stash(self, module, args, kwargs, output):
        was_replaying = self.replaying
        result = original(self, module, args, kwargs, output)
        if not was_replaying:
            cache = kwargs["past_key_values"]
            full_layer = next(i for i in range(self.start, self.end)
                              if cache.layer_types[i] == "full_attention")
            cache.key_cache[full_layer].add_(1)
        return result

    monkeypatch.setattr(HybridWindowAdapter, "_after", corrupt_stash)
    ids = torch.tensor([[5, 9, 11, 7, 6]])
    with pytest.raises(AssertionError):
        run_cache_checks(model, ids, torch.ones_like(ids), [3, 8])
    assert not model._forward_hooks
    assert all(not layer._forward_hooks and not layer._forward_pre_hooks
               for layer in model.model.layers)
