#!/usr/bin/env python3
"""Gate C batch-one native trajectory worker; target labels are never loaded."""
import argparse
from contextlib import nullcontext
from collections import Counter
from dataclasses import asdict
import functools
import gc
import json
import os
from pathlib import Path
import platform
import time

from preflight import inspect_vendor_kernels, memory, render, write_json
from prepare_preflight_inputs import measure_rows, EXPECTED_COUNTS


def load_rows(path):
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if Counter(r["benchmark"] for r in rows) != EXPECTED_COUNTS:
        raise ValueError("frozen 366 calibration membership required")
    return rows


def scalar_probe(probe, position):
    if probe is None:
        return None
    return {"entropy": probe["entropy"].reshape(-1).tolist(),
            "kl_to_final": probe["kl_to_final"].reshape(-1).tolist(),
            "projection_max_abs": probe["projection_max_abs"],
            "prediction_position": position}


def setup(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
    from tflt.loopscope.phase13_2.adapter import resolve_text_modules
    from tflt.loopscope.phase13_2.probe import RawBoundaryProbe
    runtime = {"python": platform.python_version(), "torch": torch.__version__,
               "transformers": transformers.__version__, "cuda": torch.version.cuda,
               "kernel_policy": args.kernel_policy, "checkpoint": args.checkpoint,
               "dtype": "bfloat16", "attention": args.attention_backend, "batch_size": 1,
               "visible_gpu_count": torch.cuda.device_count(),
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "worker_index": args.worker_index, "worker_count": args.worker_count}
    if torch.__version__.split("+")[0] != "2.10.0" or transformers.__version__ != "5.3.0":
        raise RuntimeError("frozen runtime drift")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("each worker must see one CUDA GPU")
    runtime.update(gpu=torch.cuda.get_device_name(),
                   total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    if "A100" not in runtime["gpu"]:
        raise RuntimeError("allocated GPU is not the authorized A100")
    write_json(args.output_dir / "runtime.json", runtime)
    optional = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule", "FusedRMSNormGated")
    calls = {}
    if args.kernel_policy == "fused":
        compatibility = inspect_vendor_kernels(impl)
        for name in optional[:-1]:
            fn = getattr(impl, name)
            def counted(*a, _fn=fn, _name=name, **kw):
                calls[_name] = calls.get(_name, 0) + 1
                return _fn(*a, **kw)
            setattr(impl, name, functools.wraps(fn)(counted))
    else:
        compatibility = {"policy": "native", "optional_functions_before_selection":
                         {n: getattr(impl, n) is not None for n in optional}}
        for name in optional:
            setattr(impl, name, None)
        impl.is_fast_path_available = False
    write_json(args.output_dir / "kernel_compatibility.json", compatibility)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != (248046, 248044):
        raise ValueError("tokenizer EOS/pad drift")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=args.attention_backend, output_loading_info=True)
    write_json(args.output_dir / "loading_info.json", info)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError("checkpoint loading did not close")
    if any(not x.startswith("mtp.") for x in info.get("unexpected_keys", [])):
        raise RuntimeError("unexpected checkpoint keys")
    model = model.to("cuda").eval()
    decoder, layers, norm, head = resolve_text_modules(model)
    if len(layers) != 32 or decoder.config.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 8:
        raise ValueError("frozen architecture drift")
    if decoder.config._attn_implementation != args.attention_backend:
        raise ValueError("full attention backend differs from requested route")
    dispatch = [{"layer": i, "norm": type(layer.linear_attn.norm).__module__ + "." + type(layer.linear_attn.norm).__name__,
                 "chunk": layer.linear_attn.chunk_gated_delta_rule.__module__,
                 "recurrent": layer.linear_attn.recurrent_gated_delta_rule.__module__}
                for i, layer in enumerate(layers) if hasattr(layer, "linear_attn")]
    write_json(args.output_dir / "constructed_dispatch.json", dispatch)
    return model, tokenizer, RawBoundaryProbe(layers, norm, head), runtime, calls


def acquire(model, tokenizer, probe, row, args, provenance, *, keep_last=False):
    import torch
    from tflt.loopscope.phase13_2.probe import generate_native_with_p0, locate_answer, replay_answer_probe
    ids = render(tokenizer, row["user_message"], "cuda")
    if ids.shape[1] != row["prompt_tokens"]:
        raise ValueError("rendered prompt length drift")
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    last = []
    first_seconds = []
    def observe(index, logits):
        if index == 0:
            torch.cuda.synchronize()
            first_seconds.append(time.monotonic() - started)
        if keep_last:
            last[:] = [index, logits.detach().cpu().clone()]
    generated = generate_native_with_p0(model, probe, ids, mask,
        max_new_tokens=8192, eos_token_ids=[248046], step_observer=observe,
        atol=0.02, rtol=0.02)
    gen_memory = memory(torch)
    gen_seconds = time.monotonic() - started
    anchor = locate_answer(tokenizer, generated["generated_ids"],
        answer_kind="boolean" if row.get("answer_spec", {}).get("kind") == "literal" else "letter",
        allowed_letters=row.get("allowed_letters", "ABCDEFGHIJ"),
        truncated=generated["truncated"], terminal_token_ids=[248046])
    torch.cuda.reset_peak_memory_stats()
    replay_started = time.monotonic()
    replay = replay_answer_probe(model, probe, ids, mask, generated["generated_ids"], anchor,
                                 atol=0.02, rtol=0.02)
    replay_memory = memory(torch)
    result = {"schema_version": 1, "kernel_policy": args.kernel_policy,
        "attention_backend": args.attention_backend,
        **{k: row[k] for k in ("identity", "benchmark", "stratum")},
        "input_ids": ids[0].tolist(), "generated_ids": generated["generated_ids"],
        "generated_text": tokenizer.decode(generated["generated_ids"], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False),
        "stop_reason": generated["stop_reason"], "truncated": generated["truncated"],
        "terminal_token_id": generated["terminal_token_id"], "answer_anchor": asdict(anchor),
        "p0": scalar_probe(generated["p0"], ids.shape[1] - 1),
        "panswer": scalar_probe(replay, None if anchor.token_index is None else ids.shape[1] + anchor.token_index - 1),
        "resources": {"generation_seconds": gen_seconds, "replay_seconds": time.monotonic() - replay_started,
            "generation_memory": gen_memory, "replay_memory": replay_memory,
            "prefill_and_p0_seconds": first_seconds[0], "oom_count": 0,
            "measured_cache_tokens": ids.shape[1] + len(generated["generated_ids"]) - 1},
        "provenance": provenance, "target_gold_loaded": False}
    return result, last


def late_shape_check(model, tokenizer, probe, row, record, last, output_dir):
    """Validate upper-tail cache and late incremental replay, never replace Panswer."""
    import torch
    from tflt.loopscope.phase13_2.probe import AnswerAnchor, _reset_native_state, replay_answer_probe, locate_answer
    from tflt.loopscope.phase13_2.preflight_generation import compare_logits
    ids = torch.tensor([record["input_ids"]], device="cuda")
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    if len(record["generated_ids"]) == 8192:
        generated = record["generated_ids"]
        anchor = AnswerAnchor("ok", 8191)
        expected = last[1]
        kind = "scientific_generation_final_prediction_engineering_replay"
    else:
        # Fixed teacher-forced text uses no label or sample outcome. The final
        # answer is a synthetic anchor, not a scientific Panswer observation.
        filler = tokenizer.encode(" Let us reason carefully.", add_special_tokens=False)
        tail = tokenizer.encode("\nFinal answer: (A)", add_special_tokens=False) + [248046]
        generated = (filler * ((8192 // len(filler)) + 1))[:8192 - len(tail)] + tail
        anchor = locate_answer(tokenizer, generated, allowed_letters="A", terminal_token_ids=[248046])
        if anchor.status != "ok" or anchor.token_index < 8100:
            raise ValueError("synthetic late anchor did not close")
        _reset_native_state(model)
        expected = None
        with torch.no_grad():
            output = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
            growing_mask = mask
            for index in range(8191):
                growing_mask = torch.cat((growing_mask, growing_mask.new_ones((1, 1))), dim=1)
                output = model(input_ids=ids.new_tensor([[generated[index]]]),
                    attention_mask=growing_mask, past_key_values=output.past_key_values,
                    use_cache=True, logits_to_keep=1)
                if index + 1 == anchor.token_index:
                    expected = output.logits[:, -1].detach().cpu().clone()
            if expected is None:
                raise AssertionError("missing teacher-forced oracle")
            del output
        kind = "fixed_teacher_forced_8192_semantic_late_anchor"
    shape_memory = memory(torch)
    torch.cuda.reset_peak_memory_stats()
    replay = replay_answer_probe(model, probe, ids, mask, generated, anchor, atol=0.02, rtol=0.02)
    comparison = compare_logits(replay["native_logits"], expected, atol=0.02, rtol=0.02)
    result = {"kind": kind, "scientific_member": False, "prompt_tokens": ids.shape[1],
        "forced_or_generated_token_count": len(generated), "measured_cache_tokens": ids.shape[1] + 8191,
        "anchor": asdict(anchor), "native_replay_comparison": comparison,
        "late_projection_max_abs": replay["projection_max_abs"],
        "shape_memory": shape_memory, "late_replay_memory": memory(torch),
        "elapsed_seconds": time.monotonic() - started, "oom_count": 0,
        "batch_size": 1, "workers_per_gpu": 1, "atol": 0.02, "rtol": 0.02}
    write_json(output_dir / "long_shape_replay.json", result)
    return result


def prior_records(roots, rows, policy, attention_backend):
    from tflt.loopscope.phase13_2.acquisition_validation import validate_record
    expected = {row["identity"]: row for row in rows}
    valid, invalid = {}, []
    for root in roots:
        for path in sorted(root.glob("**/records/*.json")):
            try:
                record = json.loads(path.read_text())
                validate_record(record, expected[record["identity"]], policy, attention_backend)
            except (ValueError, KeyError, TypeError) as error:
                invalid.append({"path": str(path), "error": str(error)})
                continue
            identity = record["identity"]
            if identity in valid and valid[identity] != record:
                raise ValueError("conflicting valid prior identity: " + identity)
            valid[identity] = record
    return valid, invalid


def run(args, attention_trace):
    from tflt.loopscope.phase13_2.acquisition_validation import validate_record, stable_shards
    started = time.monotonic()
    raw = load_rows(args.calibration)
    prior, invalid = prior_records(args.prior_root, raw, args.kernel_policy, args.attention_backend)
    write_json(args.output_dir / "resume.json", {"prior_roots": [str(p) for p in args.prior_root],
               "valid_identities": sorted(prior), "invalid_records_preserved": invalid})
    model, tokenizer, probe, runtime, calls = setup(args)
    if args.mode == "admission" and args.attention_backend == "sdpa":
        from tflt.loopscope.phase13_2.attention_preflight import verify_sdpa
        write_json(args.output_dir / "sdpa_preflight.json", verify_sdpa(model, tokenizer, probe))
    rows = measure_rows(raw, tokenizer)
    provenance = {"runtime": runtime, "source_manifest": str(args.calibration),
        "package": json.loads((Path(__file__).resolve().parents[3] / "package_manifest.json").read_text()),
        "mode": args.mode, "atol": 0.02, "rtol": 0.02,
        "max_new_tokens": 8192, "enable_thinking": False, "do_sample": False,
        "eos_token_id": 248046, "pad_token_id": 248044}
    indices = {r["identity"]: i for i, r in enumerate(sorted(rows, key=lambda r: r["identity"]))}
    completed = []
    if args.mode == "admission":
        row = min(rows, key=lambda r: (-r["prompt_tokens"], r["identity"]))
        if row["prompt_tokens"] != 1914 or row["benchmark"] != "mmlu_pro" or row["source_index"] != 58:
            raise ValueError("frozen longest representative drift")
        if row["identity"] in prior:
            # An already valid scientific canary is not regenerated on retry.
            record, last = prior[row["identity"]], []
            # No old per-step logits are stored. Recheck shape using the fixed
            # teacher-forced engineering path instead of rerunning generation.
            shape_record = dict(record, generated_ids=record["generated_ids"][:1])
        else:
            record, last = acquire(model, tokenizer, probe, row, args, provenance, keep_last=True)
            validate_record(record, row, args.kernel_policy, args.attention_backend)
            write_json(args.output_dir / "records" / f"{indices[row['identity']]:06d}.json", record)
            shape_record = record
        shape = late_shape_check(model, tokenizer, probe, row, shape_record, last, args.output_dir)
        completed.append(row["identity"])
        write_json(args.output_dir / "admission.json", {"status": "ADMISSION_COMPLETE",
            "kernel_policy": args.kernel_policy, "attention_backend": args.attention_backend,
            "identity": row["identity"],
            "scientific_record_reused": row["identity"] in prior,
            "prompt_tokens": row["prompt_tokens"], "full_budget": 8192,
            "shape": shape, "workers_per_gpu": 1, "elapsed_seconds": time.monotonic() - started,
            "remaining_worst_case_worker_hours": 365 * 2 * 8192 / max(1, len(record['generated_ids']) / record['resources']['generation_seconds']) / 3600,
            "limitation": "one worker per A100 measured; no concurrent packing validated"})
    else:
        assigned = stable_shards(rows, args.worker_count)[args.worker_index]
        for row in assigned:
            if row["identity"] in prior:
                continue
            progress = {"identity": row["identity"], "completed": len(completed), "time_unix": time.time()}
            (args.output_dir / "progress.json").write_text(json.dumps(progress))
            record, _ = acquire(model, tokenizer, probe, row, args, provenance)
            validate_record(record, row, args.kernel_policy, args.attention_backend)
            write_json(args.output_dir / "records" / f"{indices[row['identity']]:06d}.json", record)
            completed.append(row["identity"])
            gc.collect()
    if args.kernel_policy == "fused" and not all(calls.get(k, 0) > 0 for k in
            ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")):
        if completed:
            raise RuntimeError("required fused dispatch not observed")
    write_json(args.output_dir / "kernel_calls.json", calls)
    if args.attention_backend == "sdpa":
        if completed and (not attention_trace["prefill_calls"] or not attention_trace["decode_calls"]):
            raise RuntimeError("SDPA actual prefill/decode calls were not observed")
        write_json(args.output_dir / "attention_dispatch.json", attention_trace)
    write_json(args.output_dir / "summary.json", {"status": "COMPLETE", "kernel_policy": args.kernel_policy,
        "completed_identities": completed, "prior_valid_count": len(prior), "oom_count": 0,
        "elapsed_seconds": time.monotonic() - started, "worker_index": args.worker_index})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kernel-policy", choices=["native", "fused"], required=True)
    parser.add_argument("--attention-backend", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=8)
    parser.add_argument("--mode", choices=["admission", "full"], required=True)
    parser.add_argument("--prior-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.worker_count != 8 or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("frozen eight independent worker shards")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "records").mkdir()
    try:
        from tflt.loopscope.phase13_2.attention_preflight import trace_sdpa
        with trace_sdpa() if args.attention_backend == "sdpa" else nullcontext(None) as trace:
            run(args, trace)
    except BaseException as error:
        write_json(args.output_dir / "failure.json", {"type": type(error).__name__, "message": str(error),
                   "oom": "out of memory" in str(error).lower(), "time_unix": time.time()})
        raise


if __name__ == "__main__":
    main()
