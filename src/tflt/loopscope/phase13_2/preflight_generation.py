"""Bounded native generate oracle for Gate B; saves scalars, not full logits."""
from dataclasses import asdict

from .probe import (
    AnswerAnchor, _reset_native_state, generate_native_with_p0,
    locate_answer, replay_answer_probe,
)


def compare_logits(actual, expected, *, atol, rtol):
    import torch
    actual, expected = actual.detach().float().cpu(), expected.detach().float().cpu()
    delta = (actual - expected).abs()
    result = {"max_abs": float(delta.max()),
              "argmax_equal": bool(torch.equal(actual.argmax(-1), expected.argmax(-1)))}
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    if not result["argmax_equal"]:
        raise AssertionError("greedy argmax differs from native generate")
    return result


def native_generate(model, input_ids, attention_mask, *, max_new_tokens,
                    eos_id, pad_id, capture_logits=False):
    """Call Transformers GenerationMixin, independent of our handwritten loop.

    A fresh GenerationConfig prevents checkpoint-specific sampling or penalties.
    Raw forward logits captured before generation processing are held on CPU
    only for the bounded comparison; they are never serialized.
    """
    import torch
    from transformers import GenerationConfig
    if model.training or input_ids.shape[0] != 1 or not bool(attention_mask.bool().all()):
        raise ValueError("single unpadded eval example required")
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                              max_new_tokens=max_new_tokens,
                              eos_token_id=[eos_id], pad_token_id=pad_id)
    logits = []
    handle = None
    if capture_logits:
        def record(module, args, output):
            logits.append(output.logits[:, -1].detach().cpu().clone())
        handle = model.register_forward_hook(record)
    _reset_native_state(model)
    try:
        with torch.no_grad():
            sequences = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                       generation_config=config, logits_to_keep=1)
    finally:
        if handle is not None:
            handle.remove()
    generated = sequences[0, input_ids.shape[1]:].tolist()
    if capture_logits and len(logits) != len(generated):
        raise AssertionError("native generate forward count differs from generated steps")
    ended = bool(generated and generated[-1] == eos_id)
    return {"generated_ids": generated, "truncated": not ended,
            "stop_reason": "eos" if ended else "max_new_tokens",
            "terminal_token_id": eos_id if ended else None,
            "generation_config": config.to_dict()}, logits


def verify_generation(model, tokenizer, probe, input_ids, attention_mask, *,
                      max_new_tokens, eos_id, pad_id, answer_kind="letter",
                      allowed_letters="ABCDEFGHIJ", atol=0.02, rtol=0.02):
    native, oracle = native_generate(model, input_ids, attention_mask,
        max_new_tokens=max_new_tokens, eos_id=eos_id, pad_id=pad_id, capture_logits=True)
    steps = []
    def observe(index, logits):
        if index >= len(oracle):
            raise AssertionError("handwritten loop exceeds native generate steps")
        steps.append({"step": index, **compare_logits(logits, oracle[index], atol=atol, rtol=rtol)})
    generated = generate_native_with_p0(model, probe, input_ids, attention_mask,
        max_new_tokens=max_new_tokens, eos_token_ids=[eos_id], step_observer=observe,
        atol=atol, rtol=rtol)
    if generated["generated_ids"] != native["generated_ids"]:
        raise AssertionError("handwritten generation token IDs differ from native generate")
    if generated["stop_reason"] != native["stop_reason"]:
        raise AssertionError("native and handwritten termination differ")
    anchor = locate_answer(tokenizer, native["generated_ids"], answer_kind=answer_kind,
        allowed_letters=allowed_letters, truncated=native["truncated"], terminal_token_ids=[eos_id])
    replays = []
    # A missing semantic answer remains missing. Separate engineering positions
    # still verify the cache path; they cannot stand in for Panswer acceptance.
    indices = sorted({0, min(2, len(oracle) - 1), len(oracle) - 1})
    for index in indices:
        result = replay_answer_probe(model, probe, input_ids, attention_mask,
            native["generated_ids"], AnswerAnchor("ok", index), atol=atol, rtol=rtol)
        replays.append({"kind": "engineering_position", "token_index": index,
            "projection_max_abs": result["projection_max_abs"],
            **compare_logits(result["native_logits"], oracle[index], atol=atol, rtol=rtol)})
        del result
    semantic = None
    if anchor.status == "ok":
        result = replay_answer_probe(model, probe, input_ids, attention_mask,
            native["generated_ids"], anchor, atol=atol, rtol=rtol)
        semantic = {"kind": "semantic_panswer", "token_index": anchor.token_index,
            "projection_max_abs": result["projection_max_abs"],
            **compare_logits(result["native_logits"], oracle[anchor.token_index], atol=atol, rtol=rtol)}
    return {**native, "atol": atol, "rtol": rtol, "step_checks": steps,
        "p0_projection_max_abs": generated["p0"]["projection_max_abs"],
        "p0_entropy": generated["p0"]["entropy"].tolist(),
        "p0_kl": generated["p0"]["kl_to_final"].tolist(),
        "answer_anchor": asdict(anchor), "semantic_panswer_check": semantic,
        "engineering_replays": replays}
