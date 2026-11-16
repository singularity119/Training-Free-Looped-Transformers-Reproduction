"""Native dual-position probes; anchor grammar is a Gate A proposal, not scoring.

No gold or option text is consulted. A supported final commitment must terminate
the decoded response: ``Answer: (A)``, ``Final answer: A``, or ``So the answer is
(A).`` (True/False for boolean tasks). Conflicting explicit commitments are
missing, even when the last one is well formed. This deliberately does not use
historical first-match or semantic scoring fallbacks.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class AnswerAnchor:
    status: str
    token_index: int | None = None  # generated-token index; prediction precedes it
    character_start: int | None = None
    value: str | None = None
    merged_marker: bool = False


def locate_answer(tokenizer, generated_ids, *, answer_kind="letter",
                  allowed_letters="ABCDEFGHIJ", truncated=False,
                  terminal_token_ids=()):
    """Locate content using original IDs, never re-encoding the decoded text."""
    if truncated:
        return AnswerAnchor("truncated")
    ids = list(generated_ids)
    while ids and ids[-1] in terminal_token_ids:
        ids.pop()
    decode = lambda x: tokenizer.decode(x, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
    text = decode(ids)
    value = r"True|False" if answer_kind == "boolean" else "[" + re.escape(allowed_letters) + "]"
    if answer_kind not in {"boolean", "letter"}:
        raise ValueError("unsupported answer kind")
    marker = r"(?:^|(?<=\n))(?:Final answer:|Answer:)[ \t]*|(?<!\S)So the answer is[ \t]+"
    pattern = re.compile(r"(?:" + marker + r")(?P<open>\()?[ \t]*(?P<answer>" + value + r")(?(open)\))(?P<end>[ \t]*\.?[ \t]*)(?=\n|$)", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        return AnswerAnchor("no_final_commitment")
    if len({m.group("answer") for m in matches}) != 1:
        return AnswerAnchor("ambiguous_commitments")
    final = matches[-1]
    if text[final.end():].strip():
        return AnswerAnchor("no_terminal_commitment")
    start = final.start("answer")
    # Binary search decoded original-ID prefixes, then verify the exact local
    # boundary. Unstable byte-decoding boundaries are missing, never guessed.
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(decode(ids[:mid])) > start:
            hi = mid
        else:
            lo = mid + 1
    before, containing = decode(ids[:lo - 1]), decode(ids[:lo])
    if not (text.startswith(before) and text.startswith(containing)
            and len(before) <= start < len(containing)):
        return AnswerAnchor("unstable_token_boundary")
    return AnswerAnchor("ok", lo - 1, start, final.group("answer"),
                        bool(text[len(before):start].strip()))


def last_attention_valid(attention_mask):
    """Return actual last valid positions, including template/special tokens."""
    import torch
    valid = attention_mask.bool()
    if valid.ndim != 2 or not valid.any(dim=1).all():
        raise ValueError("every row needs an attention-valid input token")
    positions = torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
    return positions.masked_fill(~valid, -1).max(dim=1).values


class RawBoundaryProbe:
    """Scoped hooks collect B0 and each raw block output, before final norm.

    The caller supplies the verified text layer list, final norm and LM head.
    Only the requested row is retained. Hooks are removed even on failure.
    """
    def __init__(self, layers, norm, head):
        self.layers, self.norm, self.head = list(layers), norm, head

    def capture(self, forward, positions, *, atol=1e-5, rtol=1e-4):
        import torch
        boundaries, handles, input_lengths = [], [], []

        def select(x):
            rows = torch.arange(x.shape[0], device=x.device)
            return x[rows, positions.to(x.device)].detach().clone()

        def entry(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            input_lengths.append(hidden.shape[1])
            boundaries.append(select(hidden))

        def exit_layer(module, args, output):
            boundaries.append(select(output[0] if isinstance(output, tuple) else output))

        try:
            handles.append(self.layers[0].register_forward_pre_hook(entry, with_kwargs=True))
            handles.extend(layer.register_forward_hook(exit_layer) for layer in self.layers)
            with torch.no_grad():
                output = forward()
                if len(boundaries) != len(self.layers) + 1:
                    raise RuntimeError("native path did not call every text layer exactly once")
                logits = [self.head(self.norm(x)) for x in boundaries]
                if output.logits.shape[1] == 1:
                    if not bool((positions == input_lengths[0] - 1).all()):
                        raise ValueError("last-row logits cannot verify a different probe position")
                    native = output.logits[:, 0].detach()
                else:
                    native = select(output.logits)
                torch.testing.assert_close(logits[-1], native, atol=atol, rtol=rtol)
                logp = torch.stack(logits).double().log_softmax(dim=-1)
                p = logp.exp()
                entropy = -(p * logp).sum(dim=-1)
                kl = (p * (logp - logp[-1])).sum(dim=-1)
            return output, {"entropy": entropy.cpu(), "kl_to_final": kl.cpu(),
                            "projection_max_abs": float((logits[-1].float() - native.float()).abs().max()),
                            "native_logits": native.cpu(), "raw_boundaries": boundaries}
        finally:
            for handle in handles:
                handle.remove()


def _check_single_native(model, input_ids, attention_mask):
    if model.training:
        raise ValueError("native probe requires model.eval()")
    if input_ids.shape[0] != 1 or not bool(attention_mask.bool().all()):
        raise ValueError("native acquisition currently requires one unpadded example")


def _reset_native_state(model):
    # Qwen3.5 ConditionalGeneration caches this text/multimodal position state
    # outside past_key_values. Each example and fresh replay must clear it.
    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "rope_deltas"):
        backbone.rope_deltas = None


def generate_native_with_p0(model, probe, input_ids, attention_mask, *,
                            max_new_tokens, eos_token_ids, step_observer=None, **tolerances):
    """Greedy native generation, direct P0 and original generated IDs.

    Cache is fresh per call and no loop adapter may be active. Generation uses
    the same one-token cached forward path used by answer replay below.
    """
    import torch
    _check_single_native(model, input_ids, attention_mask)
    _reset_native_state(model)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    with torch.no_grad():
        output, p0 = probe.capture(lambda: model(input_ids=input_ids,
            attention_mask=attention_mask, use_cache=True, logits_to_keep=1),
            last_attention_valid(attention_mask), **tolerances)
        generated, mask = [], attention_mask
        for _ in range(max_new_tokens):
            if step_observer is not None:
                step_observer(len(generated), output.logits[:, -1])
            token = int(output.logits[0, -1].argmax())
            generated.append(token)
            if token in eos_token_ids:
                return {"generated_ids": generated, "p0": p0, "truncated": False,
                        "stop_reason": "eos", "terminal_token_id": token}
            if len(generated) < max_new_tokens:
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
                output = model(input_ids=input_ids.new_tensor([[token]]),
                    attention_mask=mask, past_key_values=output.past_key_values,
                    use_cache=True, logits_to_keep=1)
    return {"generated_ids": generated, "p0": p0, "truncated": True,
            "stop_reason": "max_new_tokens", "terminal_token_id": None}


def replay_answer_probe(model, probe, input_ids, attention_mask, generated_ids,
                        anchor, **tolerances):
    """Fresh prompt cache followed by exact original-ID, one-token replay.

    token_index==0 means the answer is predicted at P0, a valid natural
    coincidence; missing anchors return None and are never replaced by P0.
    """
    import torch
    if anchor.status != "ok":
        return None
    _check_single_native(model, input_ids, attention_mask)
    _reset_native_state(model)
    index = anchor.token_index
    if index is None or not 0 <= index < len(generated_ids):
        raise ValueError("anchor outside generated token IDs")
    with torch.no_grad():
        forward = lambda: model(input_ids=input_ids, attention_mask=attention_mask,
                                use_cache=True, logits_to_keep=1)
        if index == 0:
            return probe.capture(forward, last_attention_valid(attention_mask), **tolerances)[1]
        output, mask = forward(), attention_mask
        for step in range(index):
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            def forward_step():
                return model(input_ids=input_ids.new_tensor([[generated_ids[step]]]),
                    attention_mask=mask, past_key_values=output.past_key_values,
                    use_cache=True, logits_to_keep=1)
            if step == index - 1:
                return probe.capture(forward_step, input_ids.new_zeros((1,)), **tolerances)[1]
            output = forward_step()
