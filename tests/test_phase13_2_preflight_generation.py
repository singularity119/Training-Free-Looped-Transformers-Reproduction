"""The oracle is GenerationMixin.generate, never a second handwritten loop."""
import pytest

from tflt.loopscope.phase13_2 import preflight_generation as check
from tflt.loopscope.phase13_2.probe import RawBoundaryProbe


def tiny_model():
    import torch
    from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Config, Qwen3_5TextConfig
    torch.manual_seed(71)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        max_position_embeddings=256,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                         "partial_rotary_factor": .5, "mrope_section": [1, 1, 0]},
    )
    config = Qwen3_5Config(text_config=config.to_dict(), vision_config={
        "depth": 1, "hidden_size": 32, "num_heads": 4,
        "intermediate_size": 48, "out_hidden_size": 32})
    config._attn_implementation = "eager"
    return Qwen3_5ForConditionalGeneration(config).eval()


class NoAnswerTokenizer:
    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def test_generate_step_logits_and_incremental_replay():
    import torch
    model = tiny_model()
    decoder = model.model.language_model
    probe = RawBoundaryProbe(decoder.layers, decoder.norm, model.lm_head)
    ids = torch.tensor([[7, 3, 11, 5]])
    result = check.verify_generation(model, NoAnswerTokenizer(), probe, ids, torch.ones_like(ids),
        max_new_tokens=4, eos_id=63, pad_id=62, atol=1e-5, rtol=1e-4)
    assert result["step_checks"]
    assert all(row["argmax_equal"] for row in result["step_checks"])
    assert result["semantic_panswer_check"] is None
    assert all(row["argmax_equal"] for row in result["engineering_replays"])
    assert not model._forward_hooks


def test_native_eos_is_preserved_and_stops_one_step():
    import torch
    model = tiny_model()
    ids = torch.tensor([[7, 3, 11, 5]])
    native, _ = check.native_generate(model, ids, torch.ones_like(ids),
        max_new_tokens=1, eos_id=63, pad_id=62)
    token = native["generated_ids"][0]
    result, logits = check.native_generate(model, ids, torch.ones_like(ids),
        max_new_tokens=4, eos_id=token, pad_id=62, capture_logits=True)
    assert result["generated_ids"] == [token]
    assert result["stop_reason"] == "eos" and not result["truncated"]
    assert len(logits) == 1


def test_logit_or_argmax_difference_is_not_hidden_by_tolerance():
    import torch
    with pytest.raises(AssertionError):
        check.compare_logits(torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]]),
                             atol=2, rtol=2)
