#!/usr/bin/env python3
"""Prepared Gate B command; execute only under a separate GPU authorization.

Loads an already staged local checkpoint. No scheduler, download or outcome
operation. The prompt is synthetic; this does not size formal long sequences.
"""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eos-id", type=int, required=True)
    parser.add_argument("--pad-id", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from tflt.loopscope.phase13_2.adapter import (
        CACHE_FIELDS, HybridWindowAdapter, WindowCacheSnapshot, resolve_text_modules,
    )
    from tflt.loopscope.phase13_2.probe import (
        AnswerAnchor, RawBoundaryProbe, generate_native_with_p0, replay_answer_probe,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("this real-weight preflight requires authorized CUDA resources")
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if tokenizer.eos_token_id != args.eos_id or tokenizer.pad_token_id != args.pad_id:
        raise ValueError("tokenizer EOS/pad differ from explicit planning binding")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError("checkpoint loading did not close: " + repr(info))
    if any(not key.startswith("mtp.") for key in info.get("unexpected_keys", [])):
        raise RuntimeError("unexpected checkpoint tensors: " + repr(info))
    model = model.to("cuda").eval()
    decoder, layers, norm, head = resolve_text_modules(model)
    if len(layers) != 32 or decoder.config.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 8:
        raise ValueError("checkpoint architecture differs from the frozen 32-layer model")
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Compute 2 + 3. Explain briefly. End with Final answer: (A) if it is 5, otherwise Final answer: (B)."}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt",
    ).to("cuda")
    mask = torch.ones_like(ids)
    probe = RawBoundaryProbe(layers, norm, head)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        generated = generate_native_with_p0(model, probe, ids, mask,
            max_new_tokens=8, eos_token_ids=[args.eos_id], atol=0.02, rtol=0.02)
        # Engineering replay position only: not a semantic answer/selector row.
        replay_index = min(2, len(generated["generated_ids"]) - 1)
        replay = replay_answer_probe(model, probe, ids, mask, generated["generated_ids"],
            AnswerAnchor("ok", replay_index), atol=0.02, rtol=0.02)
        model.model.rope_deltas = None
        native = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
        native_logits = native.logits.clone()
        native_prefill_cache = WindowCacheSnapshot(native.past_key_values, range(32))
        decode_logits = []
        for token in generated["generated_ids"][:2]:
            native = model(input_ids=ids.new_tensor([[token]]), past_key_values=native.past_key_values,
                           use_cache=True, logits_to_keep=1)
            decode_logits.append(native.logits.clone())
        del native
        checks = []
        for start in range(10, 14):
            model.model.rope_deltas = None
            with HybridWindowAdapter(model, start, k=1, step=1) as adapter:
                output = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
                torch.testing.assert_close(output.logits, native_logits, atol=0.02, rtol=0.02)
                for token, expected in zip(generated["generated_ids"][:2], decode_logits):
                    output = model(input_ids=ids.new_tensor([[token]]),
                        past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
                    torch.testing.assert_close(output.logits, expected, atol=0.02, rtol=0.02)
                checks.append({"start": start, "counts": adapter.last_counts,
                               "cache_length": output.past_key_values.get_seq_length()})
            model.model.rope_deltas = None
            with HybridWindowAdapter(model, start, k=2, step=0.5) as adapter:
                output = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
                for field in CACHE_FIELDS:
                    for index in range(start, start + 4):
                        expected = native_prefill_cache.state[field][index]
                        actual = getattr(output.past_key_values, field)[index]
                        if expected is None:
                            assert actual is None
                        else:
                            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
                for token in generated["generated_ids"][:2]:
                    before = output.past_key_values.get_seq_length()
                    output = model(input_ids=ids.new_tensor([[token]]),
                        past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
                    assert output.past_key_values.get_seq_length() == before + 1
                checks.append({"start": start, "counts": adapter.last_counts,
                               "cache_length": output.past_key_values.get_seq_length()})
    torch.cuda.synchronize()
    evidence = {"kind": "synthetic_real_weight_preflight", "checkpoint": str(args.checkpoint),
        "loading_info": info, "eos_id": args.eos_id, "pad_id": args.pad_id,
        "prompt_tokens": ids.shape[1], "generated_ids": generated["generated_ids"],
        "p0_entropy": generated["p0"]["entropy"].tolist(),
        "engineering_replay_index": replay_index, "replay_entropy": replay["entropy"].tolist(),
        "four_phase_checks": checks, "elapsed_seconds": time.monotonic() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(),
        "limitation": "No formal resource sizing or scientific answer-anchor claim; representative workload checks remain required in Gate B."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(evidence, handle, indent=2)


if __name__ == "__main__":
    main()
