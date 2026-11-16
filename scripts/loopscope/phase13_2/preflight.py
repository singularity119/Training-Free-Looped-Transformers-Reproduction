#!/usr/bin/env python3
"""Gate B real-weight command. Preparation does not authorize GPU execution."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def select_native_linear_kernels(implementation):
    """Select the pinned implementation's existing torch dispatch before construction.

    Vendor packages remain installed; this process explicitly uses the frozen
    native path regardless of optional kernels bundled into the official image.
    """
    names = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
             "fused_recurrent_gated_delta_rule", "FusedRMSNormGated")
    before = {name: getattr(implementation, name) is not None for name in names}
    for name in names:
        setattr(implementation, name, None)
    implementation.is_fast_path_available = False
    return before


def render(tokenizer, text, device):
    # Transformers 5.3 defaults to BatchEncoding, not a tensor.
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
        return_tensors="pt").to(device)


def memory(torch):
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "allocated_bytes_at_end": torch.cuda.memory_allocated()}


def representative_case(model, tokenizer, probe, row, *, budget, eos_id, atol, rtol):
    import torch
    from tflt.loopscope.phase13_2.probe import (
        generate_native_with_p0, locate_answer, replay_answer_probe,
    )
    ids = render(tokenizer, row["user_message"], "cuda")
    if ids.shape[1] != row["prompt_tokens"]:
        raise ValueError("representative tokenizer length drift")
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    step_times = []
    def observe(index, logits):
        torch.cuda.synchronize()
        step_times.append(time.monotonic() - started)
    generated = generate_native_with_p0(model, probe, ids, mask,
        max_new_tokens=budget, eos_token_ids=[eos_id], step_observer=observe,
        atol=atol, rtol=rtol)
    generation_memory = memory(torch)
    generation_seconds = time.monotonic() - started
    spec = row.get("answer_spec", {})
    kind = "boolean" if spec.get("kind") == "literal" else "letter"
    anchor = locate_answer(tokenizer, generated["generated_ids"],
        answer_kind=kind, allowed_letters=row.get("allowed_letters", "ABCDEFGHIJ"),
        truncated=generated["truncated"], terminal_token_ids=[eos_id])
    torch.cuda.reset_peak_memory_stats()
    replay_started = time.monotonic()
    replay = replay_answer_probe(model, probe, ids, mask, generated["generated_ids"],
                                 anchor, atol=atol, rtol=rtol)
    replay_memory = memory(torch)
    replay_seconds = time.monotonic() - replay_started
    tokens = len(generated["generated_ids"])
    return {"identity": row["identity"], "benchmark": row["benchmark"],
        "prompt_tokens": ids.shape[1], "decode_budget": budget,
        "generated_ids": generated["generated_ids"], "generated_tokens": tokens,
        "stop_reason": generated["stop_reason"], "terminal_token_id": generated["terminal_token_id"],
        "answer_anchor": asdict(anchor), "generation_seconds": generation_seconds,
        "prefill_and_p0_seconds": step_times[0],
        "cached_decode_seconds": step_times[-1] - step_times[0],
        "cached_decode_tokens_per_second": ((tokens - 1) / (step_times[-1] - step_times[0])
                                            if tokens > 1 else None),
        "generation_memory": generation_memory, "replay_memory": replay_memory,
        "replay_seconds": replay_seconds,
        "p0_projection_max_abs": generated["p0"]["projection_max_abs"],
        "panswer_projection_max_abs": None if replay is None else replay["projection_max_abs"],
        "measured_cache_tokens": int(ids.shape[1]) + tokens - 1,
        "full_8192_generation_measured": False,
        "limitation": "Batch1 calibration extrema and bounded native decode; no formal packing claim."}


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as implementation
    from tflt.loopscope.phase13_2.adapter import resolve_text_modules
    from tflt.loopscope.phase13_2.probe import RawBoundaryProbe
    from tflt.loopscope.phase13_2.preflight_generation import verify_generation
    from tflt.loopscope.phase13_2.preflight_cache import run_cache_checks
    started = time.monotonic()
    optional = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule", "FusedRMSNormGated")
    available_fused = select_native_linear_kernels(implementation)
    runtime = {"available_fused_functions_before_selection": available_fused,
        "kernel_policy": "explicit native torch dispatch; vendor packages unchanged", "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "visible_gpu_count": torch.cuda.device_count(),
        "optional_fused_functions": {name: getattr(implementation, name) is not None for name in optional},
        "checkpoint": str(args.checkpoint), "atol": args.atol, "rtol": args.rtol,
        "dtype": "bfloat16", "attention": "eager", "requested_gpu_count": 1}
    if torch.cuda.is_available():
        runtime.update(gpu=torch.cuda.get_device_name(),
                       total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    write_json(args.output_dir / "runtime.json", runtime)
    if torch.__version__.split("+")[0] != "2.10.0" or transformers.__version__ != "5.3.0":
        raise RuntimeError("requires pinned torch2.10.0/transformers5.3.0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("authorized preflight requires exactly one visible CUDA GPU")
    if any(runtime["optional_fused_functions"].values()):
        raise RuntimeError("optional fused kernels present; native torch fallback environment required")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if tokenizer.eos_token_id != args.eos_id or tokenizer.pad_token_id != args.pad_id:
        raise ValueError("tokenizer EOS/pad differ from planning binding")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", output_loading_info=True)
    write_json(args.output_dir / "loading_info.json", info)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError("checkpoint loading did not close; see loading_info.json")
    if any(not key.startswith("mtp.") for key in info.get("unexpected_keys", [])):
        raise RuntimeError("unexpected checkpoint tensors; see loading_info.json")
    model = model.to("cuda").eval()
    decoder, layers, norm, head = resolve_text_modules(model)
    if len(layers) != 32 or decoder.config.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 8:
        raise ValueError("checkpoint differs from frozen 32-layer architecture")
    probe = RawBoundaryProbe(layers, norm, head)
    ids = render(tokenizer, "Compute 2 + 3. Explain in one short sentence. "
        "End on a new line with Final answer: (A) if it is 5, otherwise Final answer: (B).", "cuda")
    torch.cuda.reset_peak_memory_stats()
    short = verify_generation(model, tokenizer, probe, ids, torch.ones_like(ids),
        max_new_tokens=args.short_tokens, eos_id=args.eos_id, pad_id=args.pad_id,
        allowed_letters="AB", atol=args.atol, rtol=args.rtol)
    short.update(prompt_tokens=int(ids.shape[1]), memory=memory(torch))
    write_json(args.output_dir / "native_generation.json", short)
    # Teacher-forcing original prompt IDs remains an engineering cache check
    # even if the synthetic generation terminates at its first token.
    decode_ids = short["generated_ids"][:2]
    if len(decode_ids) < 2:
        decode_ids = ids[0, -2:].tolist()
    cache = run_cache_checks(model, ids, torch.ones_like(ids), decode_ids,
                             atol=args.atol, rtol=args.rtol)
    write_json(args.output_dir / "cache_checks.json", cache)
    with args.representatives.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    shortest = min(rows, key=lambda row: (row["prompt_tokens"], row["identity"]))
    longest = min(rows, key=lambda row: (-row["prompt_tokens"], row["identity"]))
    resource = []
    for index, row in enumerate((shortest, longest)):
        if row.get("target_gold_loaded") is not False:
            raise ValueError("expected prompt-only representative")
        result = representative_case(model, tokenizer, probe, row,
            budget=args.representative_tokens, eos_id=args.eos_id, atol=args.atol, rtol=args.rtol)
        write_json(args.output_dir / f"representative_{index}.json", result)
        resource.append(result)
    semantic_closed = short["semantic_panswer_check"] is not None
    summary = {"status": "ENGINEERING_CHECKS_COMPLETE" if semantic_closed else "SEMANTIC_ANCHOR_MISSING",
        "semantic_panswer_native_step_closed": semantic_closed,
        "elapsed_seconds": time.monotonic() - started,
        "actual_gpu_count": torch.cuda.device_count(), "oom_count": 0,
        "batch_size": 1, "representative_identities": [row["identity"] for row in resource],
        "limitations": ["GPU evidence does not constitute planning Gate PASS.",
            "No complete 8192-token generation/cache demand was measured.",
            "No formal input or outcome was accessed; no packing recommendation.",
            "Missing semantic anchor cannot be replaced with an engineering replay index."]}
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary))
    return 0 if semantic_closed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--representatives", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eos-id", type=int, default=248046, choices=[248046])
    parser.add_argument("--pad-id", type=int, default=248044, choices=[248044])
    parser.add_argument("--short-tokens", type=int, default=128, choices=[128])
    parser.add_argument("--representative-tokens", type=int, default=128, choices=[128])
    parser.add_argument("--atol", type=float, default=0.02, choices=[0.02])
    parser.add_argument("--rtol", type=float, default=0.02, choices=[0.02])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        return run(args)
    except BaseException as exc:
        write_json(args.output_dir / "failure.json", {
            "type": type(exc).__name__, "message": str(exc),
            "status": "ATTEMPT_FAILED", "retry_authorized_by_this_script": False})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
