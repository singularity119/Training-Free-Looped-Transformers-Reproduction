"""Real random Gemma 4 CPU fixtures; no checkpoint weights or calibration runs."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.11.0":
    pytest.skip("requires isolated transformers==5.11.0", allow_module_level=True)

from tflt.loopscope.gemma4_extension.probe import (
    AnswerAnchor, RawBoundaryProbe, generate_native_with_p0,
    locate_answer, replay_answer_probe,
)
from tflt.loopscope.phase13_2.probe import locate_answer as frozen_locate_answer


@pytest.fixture(params=["gemma4", "gemma4_unified"])
def model(request):
    torch.manual_seed(19)
    common = dict(
        vocab_size=32, hidden_size=16, intermediate_size=24,
        num_attention_heads=2, num_key_value_heads=1,
        num_global_key_value_heads=1, head_dim=8, global_head_dim=16,
        max_position_embeddings=128, sliding_window=8,
        final_logit_softcapping=30.0, tie_word_embeddings=False,
        eos_token_id=1, bos_token_id=2, pad_token_id=0,
    )
    if request.param == "gemma4":
        from transformers import Gemma4Config, Gemma4TextConfig, Gemma4ForConditionalGeneration
        text = Gemma4TextConfig(**common, num_hidden_layers=42,
            vocab_size_per_layer_input=32, hidden_size_per_layer_input=4,
            num_kv_shared_layers=18)
        config = Gemma4Config(text_config=text, tie_word_embeddings=False)
        cls = Gemma4ForConditionalGeneration
    else:
        from transformers import (
            Gemma4UnifiedConfig, Gemma4UnifiedTextConfig,
            Gemma4UnifiedForConditionalGeneration,
        )
        text = Gemma4UnifiedTextConfig(**common, num_hidden_layers=48,
                                     num_kv_shared_layers=0)
        config = Gemma4UnifiedConfig(text_config=text, tie_word_embeddings=False)
        cls = Gemma4UnifiedForConditionalGeneration
    config._attn_implementation = "eager"
    result = cls(config).eval()
    # Make omitting softcap measurably wrong in the random fixture.
    with torch.no_grad():
        result.lm_head.weight.mul_(200)
    return result


def make_probe(model):
    decoder = model.model.language_model
    return RawBoundaryProbe(decoder.layers, decoder.norm, model.lm_head,
                            model.config.get_text_config().final_logit_softcapping)


@torch.no_grad()
def test_real_native_generation_softcap_and_incremental_replay(model):
    probe = make_probe(model)
    ids = torch.tensor([[2, 7, 9, 3, 4, 8, 5]])
    mask = torch.ones_like(ids)
    first = model(input_ids=ids, attention_mask=mask, use_cache=True,
                  logits_to_keep=1).logits[:, -1]
    suppress = [int(first.argmax())]
    observed = []
    result = generate_native_with_p0(model, probe, ids, mask,
        max_new_tokens=4, eos_token_ids=[], suppress_token_ids=suppress,
        step_observer=lambda step, raw: observed.append(raw.detach().clone()))
    native = model.generate(input_ids=ids, attention_mask=mask,
        do_sample=False, max_new_tokens=4, eos_token_id=None, pad_token_id=0,
        suppress_tokens=suppress)
    assert result["generated_ids"] == native[0, ids.shape[1]:].tolist()
    assert result["generated_ids"][0] != suppress[0]
    assert result["stop_reason"] == "max_new_tokens"
    assert result["terminal_token_id"] is None and result["truncated"]
    p0 = result["p0"]
    layer_count = model.config.get_text_config().num_hidden_layers
    assert p0["entropy"].shape == (layer_count + 1, 1)
    assert p0["kl_to_final"][-1].item() == 0
    assert p0["boundary_sequence_lengths"] == [ids.shape[1]] * (layer_count + 1)
    torch.testing.assert_close(p0["native_logits"], first)
    torch.testing.assert_close(observed[0], first)
    uncapped = model.lm_head(model.model.language_model.norm(p0["raw_boundaries"][-1]))
    assert float((uncapped - p0["native_logits"]).abs().max()) > .01
    assert float(p0["native_logits"].abs().max()) <= 30
    assert torch.isfinite(p0["entropy"]).all()
    # Each selected step uses a fresh prompt cache and original generated IDs.
    # The last replay passes the fixture's local-attention window length.
    for index in (0, 1, 3):
        answer = replay_answer_probe(model, probe, ids, mask,
            result["generated_ids"], AnswerAnchor("ok", index))
        torch.testing.assert_close(answer["native_logits"], observed[index])
        assert answer["entropy"].shape == (layer_count + 1, 1)
        assert answer["kl_to_final"][-1].item() == 0
    # Suppression must never modify full-vocabulary probe probabilities.
    logp = first.double().log_softmax(-1)
    expected_entropy = -(logp.exp() * logp).sum(-1)
    torch.testing.assert_close(p0["entropy"][-1], expected_entropy)
    assert all(not layer._forward_hooks for layer in probe.layers)
    assert not probe.layers[0]._forward_pre_hooks


@torch.no_grad()
def test_real_eos_stop_and_native_state_is_fresh(model):
    probe = make_probe(model)
    ids = torch.tensor([[2, 3, 4]])
    mask = torch.ones_like(ids)
    raw = model(input_ids=ids, attention_mask=mask, use_cache=True).logits[:, -1]
    eos = int(raw.argmax())
    result = generate_native_with_p0(model, probe, ids, mask,
        max_new_tokens=3, eos_token_ids=[eos])
    assert result["generated_ids"] == [eos]
    assert result["stop_reason"] == "eos"
    assert not result["truncated"] and result["terminal_token_id"] == eos
    again = generate_native_with_p0(model, probe, ids, mask,
        max_new_tokens=3, eos_token_ids=[eos])
    assert again["generated_ids"] == result["generated_ids"]
    torch.testing.assert_close(again["p0"]["entropy"], result["p0"]["entropy"])
    assert replay_answer_probe(model, probe, ids, mask, [], AnswerAnchor("missing")) is None


def test_frozen_anchor_protocol_is_reused():
    assert locate_answer is frozen_locate_answer
    class Tokenizer:
        pieces = ["Reasoning\n", "Final answer: (B)", "<turn_end>"]
        def decode(self, ids, **kwargs):
            return "".join(self.pieces[i] for i in ids)
    anchor = locate_answer(Tokenizer(), [0, 1, 2], terminal_token_ids=[2])
    assert anchor.status == "ok" and anchor.token_index == 1
    assert anchor.merged_marker
    assert locate_answer(Tokenizer(), [0, 1], truncated=True).status == "truncated"


def test_hooks_removed_on_forward_failure(model):
    probe = make_probe(model)
    def fail():
        raise RuntimeError("synthetic forward failure")
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        probe.capture(fail, torch.tensor([0]))
    assert all(not layer._forward_hooks for layer in probe.layers)
    assert not probe.layers[0]._forward_pre_hooks
