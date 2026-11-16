"""Targeted anchor and native cached probe-path checks; no model weights."""
from types import SimpleNamespace

import pytest

from tflt.loopscope.phase13_2.probe import (
    AnswerAnchor, RawBoundaryProbe, generate_native_with_p0,
    last_attention_valid, locate_answer, replay_answer_probe,
)


class Tokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)


@pytest.mark.parametrize("text,kind,status,value", [
    ("Reasoning\nAnswer: (C).", "letter", "ok", "C"),
    ("Reasoning. So the answer is False.", "boolean", "ok", "False"),
    ("Answer: A\nAnswer: B", "letter", "ambiguous_commitments", None),
    ("Answer: A\nMore reasoning", "letter", "no_terminal_commitment", None),
    ("Answer: A or B", "letter", "no_final_commitment", None),
    ("No answer", "letter", "no_final_commitment", None),
])
def test_terminal_grammar(text, kind, status, value):
    anchor = locate_answer(Tokenizer(list(text)), list(range(len(text))), answer_kind=kind)
    assert (anchor.status, anchor.value) == (status, value)


def test_original_id_merged_marker_and_eos():
    tokenizer = Tokenizer(["reason\n", "Answer: (B)", "<eos>"])
    anchor = locate_answer(tokenizer, [0, 1, 2], terminal_token_ids=[2])
    assert anchor.token_index == 1 and anchor.merged_marker
    assert locate_answer(tokenizer, [0, 1], truncated=True).status == "truncated"
    spaced = locate_answer(Tokenizer(["Answer:", " B"]), [0, 1])
    assert spaced.token_index == 1 and not spaced.merged_marker


def fixture_model():
    torch = pytest.importorskip("torch")

    class Block(torch.nn.Module):
        def forward(self, x):
            return x * 1.2 + 0.3

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(19)
            self.embedding = torch.nn.Embedding(17, 8)
            self.layers = torch.nn.ModuleList([Block(), Block()])
            self.norm = torch.nn.LayerNorm(8)
            self.head = torch.nn.Linear(8, 17, bias=False)
            self.calls = []

        def forward(self, input_ids, attention_mask, use_cache, past_key_values=None,
                    logits_to_keep=0):
            self.calls.append((input_ids.shape[1], past_key_values is not None))
            x = self.embedding(input_ids)
            # A recurrence makes one-token cache replay observable.
            state = torch.zeros_like(x[:, 0]) if past_key_values is None else past_key_values
            hidden = []
            for i in range(x.shape[1]):
                state = state * .4 + x[:, i]
                hidden.append(state)
            x = torch.stack(hidden, dim=1)
            for layer in self.layers:
                x = layer(x)
            return SimpleNamespace(logits=self.head(self.norm(x[:, -logits_to_keep:])),
                                   past_key_values=state)

    model = Model().eval()
    return torch, model, RawBoundaryProbe(model.layers, model.norm, model.head)


def test_p0_raw_boundaries_and_incremental_answer_replay():
    torch, model, probe = fixture_model()
    ids, mask = torch.tensor([[2, 3, 4]]), torch.ones((1, 3), dtype=torch.long)
    result = generate_native_with_p0(model, probe, ids, mask,
                                    max_new_tokens=4, eos_token_ids=[])
    assert result["truncated"]
    assert result["stop_reason"] == "max_new_tokens"
    assert result["terminal_token_id"] is None
    assert model.calls == [(3, False), (1, True), (1, True), (1, True)]
    p0 = result["p0"]
    assert p0["entropy"].shape == (3, 1)
    assert p0["kl_to_final"][-1].item() == 0
    model.calls.clear()
    answer = replay_answer_probe(model, probe, ids, mask, result["generated_ids"],
                                 AnswerAnchor("ok", 3))
    assert model.calls == [(3, False), (1, True), (1, True), (1, True)]
    # Independent complete-prefix forward verifies fixture recurrence and the
    # replay predictor. Production collection itself never takes this shortcut.
    full = torch.cat((ids, ids.new_tensor([result["generated_ids"][:3]])), dim=1)
    expected = model(full, torch.ones_like(full), use_cache=True).logits[:, -1]
    torch.testing.assert_close(answer["native_logits"], expected)
    replay_p0 = replay_answer_probe(model, probe, ids, mask,
                                   result["generated_ids"], AnswerAnchor("ok", 0))
    torch.testing.assert_close(replay_p0["entropy"], p0["entropy"])
    assert replay_answer_probe(model, probe, ids, mask, [], AnswerAnchor("missing")) is None
    assert not model.layers[0]._forward_pre_hooks
    assert all(not layer._forward_hooks for layer in model.layers)


def test_eos_stops_on_id_and_preserves_raw_id():
    torch, model, probe = fixture_model()
    ids = torch.tensor([[3, 4]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        first = int(model(ids, mask, use_cache=True).logits[0, -1].argmax())
    model.calls.clear()
    result = generate_native_with_p0(model, probe, ids, mask,
                                    max_new_tokens=3, eos_token_ids=[first])
    assert result["generated_ids"] == [first]
    assert result["terminal_token_id"] == first
    assert result["stop_reason"] == "eos" and not result["truncated"]
    assert model.calls == [(2, False)]


def test_hooks_removed_on_failure_and_attention_positions():
    torch, model, probe = fixture_model()
    assert last_attention_valid(torch.tensor([[1, 1, 0], [0, 1, 1]])).tolist() == [1, 2]
    def fail():
        raise RuntimeError("test forward failure")
    with pytest.raises(RuntimeError, match="test forward failure"):
        probe.capture(fail, torch.tensor([0]))
    assert not model.layers[0]._forward_pre_hooks
    assert all(not layer._forward_hooks for layer in model.layers)


def test_actual_random_qwen35_dual_native_path():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "5.3.0":
        pytest.skip("requires isolated transformers==5.3.0")
    from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Config, Qwen3_5TextConfig
    torch.manual_seed(71)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, max_position_embeddings=256,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": .5, "mrope_section": [1, 1, 0]},
    )
    config = Qwen3_5Config(text_config=config.to_dict(), vision_config={
        "depth": 1, "hidden_size": 32, "num_heads": 4,
        "intermediate_size": 48, "out_hidden_size": 32,
    })
    config._attn_implementation = "eager"
    model = Qwen3_5ForConditionalGeneration(config).eval()
    decoder = model.model.language_model
    probe = RawBoundaryProbe(decoder.layers, decoder.norm, model.lm_head)
    ids = torch.tensor([[7, 3, 11, 5]])
    mask = torch.ones_like(ids)
    result = generate_native_with_p0(model, probe, ids, mask,
                                    max_new_tokens=4, eos_token_ids=[])
    # Independent native cached loop keeps the original prediction logits;
    # compare every replay boundary to its corresponding generated step.
    with torch.no_grad():
        model.model.rope_deltas = None
        output = model(input_ids=ids, attention_mask=mask, use_cache=True)
        logits = [output.logits[:, -1].clone()]
        native_ids = [int(logits[-1].argmax())]
        for _ in range(3):
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            output = model(input_ids=ids.new_tensor([[native_ids[-1]]]),
                           attention_mask=mask, past_key_values=output.past_key_values,
                           use_cache=True)
            logits.append(output.logits[:, -1].clone())
            native_ids.append(int(logits[-1].argmax()))
    assert result["generated_ids"] == native_ids
    torch.testing.assert_close(result["p0"]["native_logits"], logits[0])
    for index in (0, 1, 3):
        answer = replay_answer_probe(model, probe, ids, torch.ones_like(ids),
                                     native_ids, AnswerAnchor("ok", index))
        torch.testing.assert_close(answer["native_logits"], logits[index])
        assert answer["entropy"].shape == (5, 1)
        assert answer["kl_to_final"][-1].item() == 0
    assert all(not layer._forward_hooks for layer in decoder.layers)
    assert not decoder.layers[0]._forward_pre_hooks
