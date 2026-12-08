#!/usr/bin/env python3
"""Gemma E4B Gate E batch-one eager generation and bounded runtime admission.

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

from acquisition import setup, memory, render, write as write_json


def window_config(manifest, start):
    from tflt.loopscope.phase13_2.evaluation_contract import GROUPS
    if (manifest["max_new_tokens"], manifest["kernel_policy"],
            manifest["attention_implementation"], manifest["dtype"]) != (
            8192, "native_torch", "eager", "bfloat16"):
        raise ValueError("frozen Gate E runtime drift")
    if start != 17 or len(manifest["windows"]) != 1 or manifest["target_gold_loaded"] is not False:
        raise ValueError("only gold-free E4B [17,21) is authorized")
    if (manifest["eos_token_id"], manifest["pad_token_id"], manifest["do_sample"],
            manifest["enable_thinking"]) != ([1, 106, 50], 0, False, False):
        raise ValueError("frozen generation semantics differ")
    matches = [w for w in manifest["windows"] if w["window"] == [start, start + 4]]
    if len(matches) != 1 or tuple(c["group_id"] for c in matches[0]["configurations"]) != GROUPS:
        raise ValueError("frozen window or eighteen configurations differ")
    return matches[0]


def pairs(rows, configurations):
    return [(ci * len(rows) + ri, cell, row)
            for ci, cell in enumerate(configurations) for ri, row in enumerate(rows)]


def validate_record(record, row, cell, start, pair_index, model_key="e4b", model_name="gemma-4-E4B-it"):
    expected = dict(identity=row["identity"], config_name=cell["group_id"],
                    model=model_key, model_name=model_name,
                    user_message=row["user_message"],
                    config=cell,
                    window=[start, start + 4], pair_index=pair_index,
                    kernel_policy="native_torch", attention_backend="eager",
                    target_gold_loaded=False, max_new_tokens=8192)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("record identity/runtime differs from frozen pair")
    generated = record["generated_ids"]
    if not generated or len(generated) > 8192 or any(type(x) is not int or x < 0 for x in generated):
        raise ValueError("invalid generated tokens")
    ended = generated[-1] in (1, 106, 50)
    if any(x in (1, 106, 50) for x in generated[:-1]):
        raise ValueError("generation continued past EOS")
    if record.get("terminal_token_id") != (generated[-1] if ended else None):
        raise ValueError("terminal token mismatch")
    if {"gold", "target_gold", "correct", "accuracy", "target_answer"} & record.keys():
        raise ValueError("unexpected target/outcome field")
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


def managers(model, tokenizer, ids, cell, start, identity, bench=None):
    from tflt.loopscope.gemma4_extension.spectral_evaluation import (
        make_runtime, GemmaSpectralWindowAdapter, generation_forward_context)
    if cell.get("direction_estimator") == "sfa_power":
        from sfa_runtime import make_runtime as historical_sfa
        runtime = historical_sfa(cell, {"gpqa_main":"GPQA","mmlu_pro":"MMLU-Pro","logiqa2":"LogiQA","bbh":"BBH"}[bench])
    else:
        runtime = make_runtime(cell)
    adapter = (None if cell["policy"] == "native" else
               GemmaSpectralWindowAdapter(model, start, cell, runtime))
    context = generation_forward_context(model, runtime, identity, ids[0].tolist(),
        special_ids=tokenizer.all_special_ids, pad_token_id=0)
    return runtime, adapter, context


def greedy_generate(model, ids, *, max_new_tokens=8192, observer=None, suppress=()):
    """Same native cached greedy loop as Gemma C, without diagnostic probes."""
    import torch
    if model.training or ids.ndim != 2 or ids.shape[0] != 1 or max_new_tokens < 1:
        raise ValueError("requires eval batch-one prompt and positive token budget")
    mask, cache, tokens = torch.ones_like(ids), None, []
    with torch.inference_mode():
        for step in range(max_new_tokens):
            output = model(input_ids=ids if not tokens else ids.new_tensor([[tokens[-1]]]),
                attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            logits = output.logits[:, -1]
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("nonfinite generation logits")
            if observer is not None:
                observer(step, logits)
            if suppress:
                logits[:, list(suppress)] = -float("inf")
            token = int(logits[0].argmax())
            tokens.append(token)
            if token in (1, 106, 50):
                return dict(generated_ids=tokens, truncated=False, stop_reason="eos", terminal_token_id=token)
            if step + 1 < max_new_tokens:
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
    return dict(generated_ids=tokens, truncated=True, stop_reason="max_new_tokens", terminal_token_id=None)


def generate_pair(model, tokenizer, row, cell, start, pair_index, provenance):
    import torch
    ids = render(tokenizer, row["user_message"], "cuda")
    runtime, adapter, context = managers(model, tokenizer, ids, cell, start, row["identity"], row["benchmark"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begun = time.monotonic()
    try:
        with context as lifecycle, adapter if adapter is not None else nullcontext():
            generated = greedy_generate(model, ids, max_new_tokens=8192, suppress=provenance["binding"]["suppress_tokens"])
        resources = memory(torch)
        seconds = time.monotonic() - begun
        tokens = generated["generated_ids"]
        result = {"schema_version": 1, "identity": row["identity"],
            "model": provenance["runtime"]["model"], "model_name": provenance["binding"]["model_name"],
            "user_message": row["user_message"],
            "benchmark": row["benchmark"], "stratum": row["stratum"], "task": row.get("task"),
            "config_name": cell["group_id"], "config": cell,
            "window": [start, start + 4], "pair_index": pair_index,
            "kernel_policy": "native_torch", "attention_backend": "eager",
            "input_ids": ids[0].tolist(), "generated_ids": tokens,
            "generated_text": tokenizer.decode(tokens, skip_special_tokens=True,
                clean_up_tokenization_spaces=False),
            "raw_generated_text": tokenizer.decode(tokens, skip_special_tokens=False,
                clean_up_tokenization_spaces=False),
            "truncated": generated["truncated"], "stop_reason": generated["stop_reason"],
            "terminal_token_id": generated["terminal_token_id"], "max_new_tokens": 8192,
            "lifecycle": compact_lifecycle(lifecycle),
            "spectral": None if runtime is None else (runtime.compact_summary() if hasattr(runtime,"compact_summary") else runtime.summary()),
            "resources": {**resources, "generation_seconds": seconds,
                "tokens_per_second": len(tokens) / seconds, "generated_tokens": len(tokens),
                "prompt_tokens": ids.shape[1], "measured_cache_tokens": ids.shape[1] + len(tokens) - 1,
                "oom_count": 0, "batch_size": 1},
            "provenance": provenance, "target_gold_loaded": False}
        return validate_record(result, row, cell, start, pair_index, result["model"], result["model_name"])
    finally:
        gc.collect()


def forced_steps(model, tokenizer, ids, cell, start, count, identity, *, check_cache=False):
    """Fixed teacher-forced IDs test cache shape without changing generation rules."""
    import torch
    from tflt.loopscope.gemma4_extension.profile import resolve_text_modules
    runtime, adapter, context = managers(model, tokenizer, ids, cell, start, identity)
    oracle = {}
    shared_oracle = {}
    handle = None
    if check_cache and adapter is not None:
        _, layers, _, _ = resolve_text_modules(model)
        def capture(module, a, kw, output):
            if not adapter.replaying:
                cache = kw["past_key_values"]
                oracle.clear()
                oracle.update({i: {field: getattr(cache.layers[i], field).detach().clone()
                    for field in ("keys", "values")} for i in range(start, min(start + 4, len(cache.layers)))})
                shared_oracle.clear()
                shared_oracle.update({key: tuple(x.detach().clone() for x in pair)
                    for key, pair in kw.get("shared_kv_states", {}).items()})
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
                    attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1,
                    **({"return_shared_kv_states": True} if check_cache else {}))
                cache = output.past_key_values
                if not bool(torch.isfinite(output.logits).all()):
                    raise ValueError("nonfinite logits")
                if check_cache:
                    maxima = {}
                    for layer, values in oracle.items():
                        for field, expected in values.items():
                            actual = getattr(cache.layers[layer], field)
                            torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)
                            maxima[f"{layer}.{field}"] = float((actual.float() - expected.float()).abs().max())
                    for key, pair in shared_oracle.items():
                        for observed, expected in zip(output.shared_kv_states[key], pair):
                            torch.testing.assert_close(observed, expected, atol=.02, rtol=.02)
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
            "spectral": None if runtime is None else (runtime.compact_summary() if hasattr(runtime,"compact_summary") else runtime.summary()), "cache_checks": checks}
        return report, logits
    finally:
        if handle is not None:
            handle.remove()
        del cache
        gc.collect()


def preflight(model, tokenizer, manifest, output_dir):
    import torch
    ids = render(tokenizer, "Compute 2 + 3. Explain briefly and end with Final answer: (A).", "cuda")
    # Verify the production loop against the pinned HF generation entry on real weights.
    with torch.inference_mode():
        reference = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            do_sample=False, max_new_tokens=32, eos_token_id=[1, 106, 50], pad_token_id=0,
            suppress_tokens=None, return_dict_in_generate=True, output_logits=True, use_cache=True)
    errors = []
    def compare(step, logits):
        expected = reference.logits[step]
        torch.testing.assert_close(logits.float(), expected.float(), atol=.02, rtol=.02)
        errors.append(float((logits.float() - expected.float()).abs().max()))
    actual_generation = greedy_generate(model, ids, max_new_tokens=32, observer=compare)
    if actual_generation["generated_ids"] != reference.sequences[0, ids.shape[1]:].tolist():
        raise AssertionError("native cached greedy differs from pinned model.generate")
    write_json(output_dir / "native_generation_parity.json", {
        "generated_ids": actual_generation["generated_ids"], "max_abs_by_step": errors,
        "exact_token_parity": True, "scientific_member": False})
    del reference
    # Cross the native 512-token sliding boundary, then decode twice for every arm.
    ids = render(tokenizer, "Check these notes. " + "A short reasoning note. " * 130, "cuda")
    if ids.shape[1] <= 512:
        raise ValueError("short fixture did not cross the sliding-window boundary")
    native = {"group_id": "Native", "policy": "native", "k": None}
    baseline, oracle = forced_steps(model, tokenizer, ids, native, 17, 3, "preflight_native", check_cache=True)
    results = []
    for start in (17,):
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
    repeated, actual = forced_steps(model, tokenizer, ids, native, 17, 3, "after_all_cells", check_cache=True)
    for observed, expected in zip(actual, oracle):
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    result = {"status": "PREFLIGHT_COMPLETE", "baseline": baseline, "checks": results,
              "native_after_all_cells": repeated, "question_isolation_exact": True, "oom_count": 0}
    write_json(output_dir / "preflight.json", result)
    return result


def run(args):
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
    if len(all_pairs) != 38574 or window["total_pairs"] != 38574:
        raise ValueError("formal E4B matrix must contain exactly 38574 pairs")
    prior, invalid = prior_pairs(args.prior_root, all_pairs, args.window_start)
    write_json(args.output_dir / "resume.json", {"valid_pair_indices": sorted(prior),
        "invalid_records_preserved": invalid, "prior_roots": [str(p) for p in args.prior_root]})
    args.model = "e4b"
    binding = manifest["runtime_binding"]
    model, tokenizer, probe, runtime = setup(args, binding)
    provenance = {"runtime": runtime, "binding": binding, "mode": args.mode,
        "manifest": str(args.manifest), "source_inputs": str(args.inputs),
        "enable_thinking": False, "do_sample": False, "eos_token_id": [1, 106, 50], "pad_token_id": 0}
    package = Path(__file__).resolve().parents[3] / "package_manifest.json"
    if package.exists():
        provenance["package"] = json.loads(package.read_text())
    completed = []
    if args.mode == "preflight":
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
    write_json(args.output_dir / "summary.json", {"status": "COMPLETE", "mode": args.mode,
        "completed_pair_indices": completed, "prior_valid_count": len(prior), "oom_count": 0,
        "worker_index": args.worker_index, "worker_count": args.worker_count})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu-model", choices=["L20Z"], default="L20Z")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-start", type=int, choices=[17], default=17)
    parser.add_argument("--mode", choices=["preflight", "admission", "packing_probe", "full"], required=True)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=16)
    parser.add_argument("--prior-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not 1 <= args.worker_count <= 64 or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("invalid worker shard")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "records").mkdir()
    try:
        run(args)
    except BaseException as error:
        write_json(args.output_dir / "failure.json", {"type": type(error).__name__,
            "message": str(error), "oom": "out of memory" in str(error).lower(), "time_unix": time.time()})
        raise


if __name__ == "__main__":
    main()
