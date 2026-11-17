#!/usr/bin/env python3
"""Gate E batch-one native/SDPA generation and bounded runtime admission.

Only prompt-only formal inputs are read. Each finished pair is written once;
truncation and parser failures do not cause regeneration.
"""
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import time

from evaluation_setup import setup
from preflight import memory, render, write_json


def window_config(manifest, start):
    from tflt.loopscope.phase13_2.evaluation_contract import GROUPS
    if (manifest["max_new_tokens"], manifest["kernel_policy"],
            manifest["attention_implementation"], manifest["dtype"]) != (
            8192, "native_torch", "sdpa", "bfloat16"):
        raise ValueError("frozen Gate E runtime drift")
    matches = [w for w in manifest["windows"] if w["window"] == [start, start + 4]]
    if len(matches) != 1 or tuple(c["group_id"] for c in matches[0]["configurations"]) != GROUPS:
        raise ValueError("frozen window or eighteen configurations differ")
    return matches[0]


def pairs(rows, configurations):
    return [(ci * len(rows) + ri, cell, row)
            for ci, cell in enumerate(configurations) for ri, row in enumerate(rows)]


def validate_record(record, row, cell, start, pair_index):
    expected = dict(identity=row["identity"], config_name=cell["group_id"],
                    config=cell,
                    window=[start, start + 4], pair_index=pair_index,
                    kernel_policy="native_torch", attention_backend="sdpa",
                    target_gold_loaded=False, max_new_tokens=8192)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("record identity/runtime differs from frozen pair")
    generated = record["generated_ids"]
    if not generated or len(generated) > 8192 or any(type(x) is not int for x in generated):
        raise ValueError("invalid generated tokens")
    ended = generated[-1] == 248046
    if (record["truncated"] != (not ended) or
            record["stop_reason"] != ("eos" if ended else "max_new_tokens") or
            (not ended and len(generated) != 8192)):
        raise ValueError("invalid generation termination")
    if not isinstance(record["generated_text"], str) or not record["input_ids"]:
        raise ValueError("incomplete prediction")
    return record


def prior_pairs(roots, all_pairs, start):
    expected = {i: (c, r) for i, c, r in all_pairs}
    valid, invalid = {}, []
    for root in roots:
        for path in sorted(root.glob("**/records/*.json")):
            try:
                record = json.loads(path.read_text())
                index = record["pair_index"]
                cell, row = expected[index]
                validate_record(record, row, cell, start, index)
            except (ValueError, KeyError, TypeError) as error:
                invalid.append(dict(path=str(path), error=str(error)))
                continue
            if index in valid and json.loads(Path(valid[index]["path"]).read_text()) != record:
                raise ValueError("conflicting valid prior pair: " + str(index))
            # A window has 38,574 long generations: retain paths, not all text
            # and token arrays in each GPU worker's host memory.
            valid[index] = dict(path=str(path))
    return valid, invalid


def compact_lifecycle(report):
    forwards = report["forwards"]
    return {"prefill_count": report["prefill_count"], "decode_count": report["decode_count"],
            "first_forward": forwards[0], "last_forward": forwards[-1]}


def managers(model, tokenizer, ids, cell, start, identity):
    from tflt.loopscope.phase13_2.spectral import (
        make_runtime, SpectralWindowAdapter, generation_forward_context)
    runtime = make_runtime(cell)
    adapter = (None if cell["policy"] == "native" else
               SpectralWindowAdapter(model, start, cell, runtime))
    context = generation_forward_context(model, runtime, identity, ids[0].tolist(),
        special_ids=tokenizer.all_special_ids, pad_token_id=248044)
    return runtime, adapter, context


def generate_pair(model, tokenizer, row, cell, start, pair_index, provenance):
    import torch
    from tflt.loopscope.phase13_2.preflight_generation import native_generate
    from tflt.loopscope.phase13_2.probe import _reset_native_state
    ids = render(tokenizer, row["user_message"], "cuda")
    runtime, adapter, context = managers(model, tokenizer, ids, cell, start, row["identity"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begun = time.monotonic()
    try:
        with context as lifecycle, adapter if adapter is not None else nullcontext():
            generated, _ = native_generate(model, ids, torch.ones_like(ids),
                max_new_tokens=8192, eos_id=248046, pad_id=248044)
        resources = memory(torch)
        seconds = time.monotonic() - begun
        tokens = generated["generated_ids"]
        result = {"schema_version": 1, "identity": row["identity"],
            "benchmark": row["benchmark"], "stratum": row["stratum"], "task": row.get("task"),
            "config_name": cell["group_id"], "config": cell,
            "window": [start, start + 4], "pair_index": pair_index,
            "kernel_policy": "native_torch", "attention_backend": "sdpa",
            "input_ids": ids[0].tolist(), "generated_ids": tokens,
            "generated_text": tokenizer.decode(tokens, skip_special_tokens=True,
                clean_up_tokenization_spaces=False),
            "raw_generated_text": tokenizer.decode(tokens, skip_special_tokens=False,
                clean_up_tokenization_spaces=False),
            "truncated": generated["truncated"], "stop_reason": generated["stop_reason"],
            "terminal_token_id": generated["terminal_token_id"], "max_new_tokens": 8192,
            "lifecycle": compact_lifecycle(lifecycle),
            "spectral": None if runtime is None else runtime.summary(),
            "resources": {**resources, "generation_seconds": seconds,
                "tokens_per_second": len(tokens) / seconds, "generated_tokens": len(tokens),
                "prompt_tokens": ids.shape[1], "measured_cache_tokens": ids.shape[1] + len(tokens) - 1,
                "oom_count": 0, "batch_size": 1},
            "provenance": provenance, "target_gold_loaded": False}
        return validate_record(result, row, cell, start, pair_index)
    finally:
        _reset_native_state(model)
        gc.collect()


def forced_steps(model, tokenizer, ids, cell, start, count, identity, *, check_cache=False):
    """Fixed teacher-forced IDs test cache shape without changing generation rules."""
    import torch
    from tflt.loopscope.phase13_2.adapter import CACHE_FIELDS, resolve_text_modules
    from tflt.loopscope.phase13_2.probe import _reset_native_state
    runtime, adapter, context = managers(model, tokenizer, ids, cell, start, identity)
    _reset_native_state(model)
    oracle = {}
    handle = None
    if check_cache and adapter is not None:
        _, layers, _, _ = resolve_text_modules(model)
        def capture(module, a, kw, output):
            if not adapter.replaying:
                cache = kw["past_key_values"]
                oracle.update({field: {i: None if getattr(cache, field)[i] is None else
                    getattr(cache, field)[i].detach().clone() for i in range(start, start + 4)}
                    for field in CACHE_FIELDS})
        # Observe the first native pass before the adapter's output hook.
        handle = layers[start + 3].register_forward_hook(capture, with_kwargs=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begun = time.monotonic()
    logits, checks, cache = [], [], None
    mask = torch.ones_like(ids)
    token = int(tokenizer.encode(" reasoning", add_special_tokens=False)[0])
    try:
        with torch.no_grad(), context as lifecycle, adapter if adapter is not None else nullcontext():
            for index in range(count):
                if index:
                    mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
                output = model(input_ids=ids if index == 0 else ids.new_tensor([[token]]),
                    attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
                if not bool(torch.isfinite(output.logits).all()):
                    raise ValueError("nonfinite logits")
                if check_cache:
                    maxima = {}
                    for field, values in oracle.items():
                        maxima[field] = 0.0
                        for layer, expected in values.items():
                            actual = getattr(cache, field)[layer]
                            if (actual is None) != (expected is None):
                                raise AssertionError("cache initialization differs from native stash")
                            if actual is not None:
                                torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)
                                maxima[field] = max(maxima[field], float((actual.float() - expected.float()).abs().max()))
                    if adapter is not None and adapter.last_counts != {"virtual_passes": cell["k"], "stash_passes": 1}:
                        raise AssertionError("virtual/stash count differs")
                    checks.append(dict(step=index, cache_length=int(cache.get_seq_length()), max_abs=maxima))
                    logits.append(output.logits.detach().cpu().clone())
                if int(cache.get_seq_length()) != ids.shape[1] + index:
                    raise AssertionError("cache does not advance once")
        resources = memory(torch)
        seconds = time.monotonic() - begun
        report = {"scientific_member": False, "config_name": cell["group_id"],
            "window": [start, start + 4], "prompt_tokens": ids.shape[1],
            "forced_prediction_steps": count, "measured_cache_tokens": ids.shape[1] + count - 1,
            "elapsed_seconds": seconds, "tokens_per_second": count / seconds,
            **resources, "oom_count": 0, "lifecycle": compact_lifecycle(lifecycle),
            "spectral": None if runtime is None else runtime.summary(), "cache_checks": checks}
        return report, logits
    finally:
        if handle is not None:
            handle.remove()
        del cache
        _reset_native_state(model)
        gc.collect()


def preflight(model, tokenizer, manifest, output_dir):
    import torch
    from tflt.loopscope.phase13_2.preflight_cache import run_cache_checks
    ids = render(tokenizer, "Compute 2 + 3. Explain briefly and end with Final answer: (A).", "cuda")
    cache = run_cache_checks(model, ids, torch.ones_like(ids), ids[0, -2:].tolist())
    write_json(output_dir / "four_phase_cache.json", cache)
    native = {"group_id": "Native", "policy": "native", "k": None}
    baseline, oracle = forced_steps(model, tokenizer, ids, native, 15, 3, "preflight_native", check_cache=True)
    results = []
    for start in (15, 13):
        k1 = {"group_id": "K1_identity", "policy": "loop", "k": 1}
        record, actual = forced_steps(model, tokenizer, ids, k1, start, 3, "k1_identity", check_cache=True)
        for observed, expected in zip(actual, oracle):
            torch.testing.assert_close(observed, expected, atol=.02, rtol=.02)
            if not torch.equal(observed.argmax(-1), expected.argmax(-1)):
                raise AssertionError("K1 argmax differs")
        results.append(record)
        for cell in window_config(manifest, start)["configurations"]:
            record, _ = forced_steps(model, tokenizer, ids, cell, start, 3,
                                     "short_" + cell["group_id"], check_cache=True)
            results.append(record)
    repeated, actual = forced_steps(model, tokenizer, ids, native, 15, 3, "after_all_cells", check_cache=True)
    for observed, expected in zip(actual, oracle):
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    result = {"status": "PREFLIGHT_COMPLETE", "baseline": baseline, "checks": results,
              "native_after_all_cells": repeated, "question_isolation_exact": True, "oom_count": 0}
    write_json(output_dir / "preflight.json", result)
    return result


def run(args, trace):
    import torch
    from tflt.loopscope.phase13_2.evaluation_contract import read_panel
    manifest = json.loads(args.manifest.read_text())
    torch.manual_seed(manifest["model_seed"])
    torch.cuda.manual_seed_all(manifest["model_seed"])
    window = window_config(manifest, args.window_start)
    torch.manual_seed(manifest["model_seed"])
    torch.cuda.manual_seed_all(manifest["model_seed"])
    rows = read_panel(args.inputs)
    all_pairs = pairs(rows, window["configurations"])
    prior, invalid = prior_pairs(args.prior_root, all_pairs, args.window_start)
    write_json(args.output_dir / "resume.json", {"valid_pair_indices": sorted(prior),
        "invalid_records_preserved": invalid, "prior_roots": [str(p) for p in args.prior_root]})
    args.kernel_policy, args.attention_backend = "native", "sdpa"
    model, tokenizer, probe, runtime, calls = setup(args)
    provenance = {"runtime": runtime, "mode": args.mode,
        "manifest": str(args.manifest), "source_inputs": str(args.inputs),
        "enable_thinking": False, "do_sample": False, "eos_token_id": 248046, "pad_token_id": 248044}
    package = Path(__file__).resolve().parents[3] / "package_manifest.json"
    if package.exists():
        provenance["package"] = json.loads(package.read_text())
    completed = []
    if args.mode == "preflight":
        from tflt.loopscope.phase13_2.attention_preflight import verify_sdpa
        write_json(args.output_dir / "sdpa_preflight.json", verify_sdpa(model, tokenizer, probe))
        preflight(model, tokenizer, manifest, args.output_dir)
    elif args.mode in ("admission", "packing_probe"):
        admission_started_unix = time.time()
        # Tokenize only: choose the actual upper-tail prompt without reading labels.
        lengths = [int(render(tokenizer, row["user_message"], "cpu").shape[1]) for row in rows]
        row_index = min(range(len(rows)), key=lambda i: (-lengths[i], rows[i]["identity"]))
        row = rows[row_index]
        ci = next(i for i, c in enumerate(window["configurations"]) if c["group_id"] == "F3")
        cell = window["configurations"][ci]
        pair_index = ci * len(rows) + row_index
        record = None
        if args.mode == "admission":
            if pair_index in prior:
                record = json.loads(Path(prior[pair_index]["path"]).read_text())
            else:
                record = generate_pair(model, tokenizer, row, cell, args.window_start, pair_index, provenance)
                write_json(args.output_dir / "records" / f"{pair_index:06d}.json", record)
            completed.append(pair_index)
        ids = render(tokenizer, row["user_message"], "cuda")
        # Multiple direction banks and B's full-spectrum SVD can peak above F3.
        # Measure their actual longest-prompt prefill, not a memory extrapolation.
        bank_shapes = []
        for name in ("K3_current_t_lambda0.5", "B", "B-MN"):
            bank_cell = next(c for c in window["configurations"] if c["group_id"] == name)
            bank_shape, _ = forced_steps(model, tokenizer, ids, bank_cell,
                args.window_start, 2, "upper_tail_bank_" + name, check_cache=False)
            bank_shapes.append(bank_shape)
        if record is not None and len(record["generated_ids"]) == 8192:
            shape = {**record["resources"], "forced_prediction_steps": 8192,
                     "kind": "retained_formal_full_budget_generation"}
        else:
            shape, _ = forced_steps(model, tokenizer, ids, cell, args.window_start, 8192,
                                    "upper_tail_shape", check_cache=False)
            shape["kind"] = "fixed_teacher_forced_upper_tail"
        result = {"status": "ADMISSION_COMPLETE" if args.mode == "admission" else "PACKING_PROBE_COMPLETE",
            "identity": row["identity"], "pair_index": pair_index, "completed_pairs": completed,
            "window": window["window"], "shape": shape,
            "bank_shapes": bank_shapes,
            "started_unix": admission_started_unix, "completed_unix": time.time(),
            "wall_seconds": time.time() - admission_started_unix,
            "peak_reserved_bytes": max([shape["peak_reserved_bytes"],
                0 if record is None else record["resources"]["peak_reserved_bytes"]] +
                [s["peak_reserved_bytes"] for s in bank_shapes]),
            "peak_allocated_bytes": max([shape["peak_allocated_bytes"],
                0 if record is None else record["resources"]["peak_allocated_bytes"]] +
                [s["peak_allocated_bytes"] for s in bank_shapes]),
            "total_memory_bytes": runtime["total_memory_bytes"],
            "tokens_per_second": shape["tokens_per_second"], "prompt_tokens": lengths[row_index],
            "measured_cache_tokens": shape["measured_cache_tokens"], "oom_count": 0,
            "batch_size": 1, "concurrent_workers_claim": "only as launched by external supervisor"}
        write_json(args.output_dir / ("admission.json" if args.mode == "admission" else "packing_probe.json"), result)
    else:
        for pair_index, cell, row in all_pairs:
            if pair_index % args.worker_count != args.worker_index or pair_index in prior:
                continue
            (args.output_dir / "progress.json").write_text(json.dumps({"pair_index": pair_index,
                "identity": row["identity"], "config_name": cell["group_id"],
                "completed": len(completed), "time_unix": time.time()}))
            record = generate_pair(model, tokenizer, row, cell, args.window_start, pair_index, provenance)
            write_json(args.output_dir / "records" / f"{pair_index:06d}.json", record)
            completed.append(pair_index)
    if not trace["prefill_calls"] or not trace["decode_calls"]:
        if args.mode != "full" or completed:
            raise RuntimeError("actual SDPA prefill/decode not observed")
    write_json(args.output_dir / "attention_dispatch.json", trace)
    write_json(args.output_dir / "summary.json", {"status": "COMPLETE", "mode": args.mode,
        "completed_pair_indices": completed, "prior_valid_count": len(prior), "oom_count": 0,
        "worker_index": args.worker_index, "worker_count": args.worker_count})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu-model", choices=["A100", "H20"], default="A100")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-start", type=int, choices=[15, 13], required=True)
    parser.add_argument("--mode", choices=["preflight", "admission", "packing_probe", "full"], required=True)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=16)
    parser.add_argument("--prior-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.worker_count < 1 or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("invalid worker shard")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "records").mkdir()
    try:
        from tflt.loopscope.phase13_2.attention_preflight import trace_sdpa
        with trace_sdpa() as trace:
            run(args, trace)
    except BaseException as error:
        write_json(args.output_dir / "failure.json", {"type": type(error).__name__,
            "message": str(error), "oom": "out of memory" in str(error).lower(), "time_unix": time.time()})
        raise


if __name__ == "__main__":
    main()
