#!/usr/bin/env python3
"""Gold-free Phase13 record closure and missing-pair inventory across fresh attempts."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from tflt.loopscope.phase11_accuracy import termination
from tflt.loopscope.phase13_runner import (
    EOS_IDS, MAX_NEW_TOKENS, assignments, extract, load_panel, require)


def validate_record(record, panel_by_index):
    index = record["panel_index"]
    require(type(index) is int and index in panel_by_index, "unknown panel index")
    item = panel_by_index[index]
    require(all(record.get(k) == v for k, v in item.items()), "panel identity/metadata differs")
    arm = record["cell_key"]
    require(arm in ("Native", "LoopK2", "C2", "A", "B", "B-MN"), "unknown arm")
    require(record.get("schema") == "loopscope.phase13.raw.v1" and record.get("status") == "OK",
            "record is not a successful Phase13 generation")
    require(record.get("target_gold_loaded") is False, "gold isolation declaration missing")
    stop = termination(record["generated_token_ids"], EOS_IDS, MAX_NEW_TOKENS)
    require(all(record.get(k) == v for k, v in stop.items()), "termination fields differ")
    require(record["prompt_token_length"] == len(record["input_token_ids"]) > 0, "prompt tokens differ")
    require(record["task"] == item["stratum"], "task differs")
    benchmark = item["stratum"] if item["stratum"] in ("gpqa_main", "logiqa2") else "bbh"
    require(record["benchmark"] == benchmark, "benchmark differs")
    if benchmark == "bbh":
        require(isinstance(record.get("answer_spec"), dict), "public BBH answer_spec missing")
    parsed = extract(record, record["raw_completion"])
    require(record["extraction"] == parsed, "frozen extraction replay differs")
    proof = record["runtime_evidence"]
    require(proof["prefill_count"] == 1 and proof["cache_growth_closed"] is True,
            "prefill/cache evidence missing")
    decode = stop["generated_token_count"] - 1
    require(proof["decode_count"] == decode, "decode count differs")
    require(proof["last_cache_length"] == record["prompt_token_length"] + decode,
            "final cache length differs")
    multiplier = 1 if arm == "Native" else 3
    require(proof["calls_per_forward_per_layer"] == multiplier and
            proof["original_layer_calls"] == {str(i): {"prefill": multiplier, "decode": decode * multiplier}
                                             for i in range(15, 19)}, "layer-call evidence differs")
    diag = record["diagnostics"]
    if arm == "Native":
        require(diag.get("status") == "NOT_APPLICABLE_NATIVE_NO_LOOP", "Native diagnostic status differs")
    else:
        require(diag["arm"] == arm and diag["identity"] == item["identity"], "diagnostic identity differs")
        require(diag["fit_count"] == 2 and diag["decode_refits"] == 0 and diag["bank_released"] is True,
                "prefill bank evidence differs")
        require([p["t"] for p in diag["prefill"]] == [0, 1], "two prefill diagnostics required")
        require(diag["forward_counts"] == {"prefill": 1, "decode": decode}, "diagnostic forwards differ")
        for p in diag["prefill"]:
            require(all(k in p for k in ("s1", "s2", "gap", "top1_energy_fraction", "projection_energy",
                                        "update_norm", "norm_before", "norm_after")), "scalar diagnostics missing")
            if item["detailed_diagnostic"]:
                require(all(k in p["detail"] for k in ("spectrum_before", "spectrum_after_actual_row_cast",
                            "top1_abs_cos", "head_principal_angles_radians")), "detailed spectra missing")
        if item["detailed_diagnostic"]:
            cross = diag["cross_step_t0_t1"]
            require(cross["comparison"] == "own_unmodified_prefill_residuals" and
                    all(k in cross for k in ("top1_abs_cos", "head_principal_angles_radians",
                                            "t0_active_rank_gamma1", "t1_active_rank_gamma1")),
                    "cross-step diagnostic missing")
    for k in ("elapsed_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
        require(isinstance(record[k], (int, float)) and math.isfinite(record[k]) and record[k] >= 0,
                "invalid cost/memory observation")
    return (index, arm), parsed["extraction_status"] not in ("ok", "unique_valid")


def inventory(panel, runs, expected_pairs=None):
    expected = {(p["panel_index"], arm): {"panel_index": p["panel_index"], "identity": p["identity"], "cell_key": arm}
                for p, arm in assignments(panel, pairs=expected_pairs)}
    by_index = {p["panel_index"]: p for p in panel}
    paths = sorted({p.resolve() for root in runs for p in Path(root).glob("**/records/*.jsonl")})
    valid, invalid, workers = {}, [], set()
    for path in paths:
        workers.add(path.parent.parent)
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key, parse_failed = validate_record(record, by_index)
                require(key in expected, "record outside expected pair set")
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                invalid.append({"path": str(path), "line": line_number, "reason": str(exc)})
                continue
            require(key not in valid, "duplicate successful pair: " + str(key))
            valid[key] = (record, parse_failed, str(path))
    # Read only worker lifecycle metadata, never scoring or gold artifacts.
    for root in runs:
        workers.update(p.parent.resolve() for name in ("summary.json", "failure.json")
                       for p in Path(root).glob("**/" + name) if (p.parent / "command_args.json").is_file())
    attempts = []
    for worker in sorted(workers):
        entry = {"worker": str(worker)}
        for name in ("summary", "failure", "env"):
            path = worker / (name + ".json")
            if path.exists():
                data = json.loads(path.read_text())
                keys = ("status", "completed", "assigned_count", "elapsed_seconds", "oom_count") if name != "env" else ("gpu", "total_memory_bytes", "packing")
                entry[name] = {k: data[k] for k in keys if k in data}
        attempts.append(entry)
    records = [v[0] for v in valid.values()]
    missing = [value for key, value in expected.items() if key not in valid]
    summary = {"schema": "loopscope.phase13.coverage.v1", "target_gold_loaded": False,
        "expected_pairs": len(expected), "valid_pairs": len(valid), "missing_pairs": len(missing),
        "complete": not missing, "invalid_records": len(invalid), "all_observed_records_valid": not invalid,
        "parse_failures": sum(v[1] for v in valid.values()),
        "valid_by_arm": dict(Counter(r["cell_key"] for r in records)),
        "valid_by_stratum": dict(Counter(r["stratum"] for r in records)),
        "truncated": sum(r["truncated"] for r in records),
        "generated_tokens": sum(r["generated_token_count"] for r in records),
        "successful_record_seconds": sum(r["elapsed_seconds"] for r in records),
        "peak_allocated_bytes": max((r["peak_allocated_bytes"] for r in records), default=0),
        "peak_reserved_bytes": max((r["peak_reserved_bytes"] for r in records), default=0),
        "worker_attempts": attempts,
        "cost_scope": "Record seconds and available worker metadata only; allocated GPU-hours require scheduler receipts and packing."}
    return summary, missing, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-pairs", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    expected = None if args.expected_pairs is None else json.loads(args.expected_pairs.read_text())
    result = inventory(load_panel(args.panel), args.runs, expected)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, data in zip(("summary.json", "missing-pairs.json", "invalid-records.json"), result):
        (args.output_dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(result[0], ensure_ascii=False))


if __name__ == "__main__":
    main()
