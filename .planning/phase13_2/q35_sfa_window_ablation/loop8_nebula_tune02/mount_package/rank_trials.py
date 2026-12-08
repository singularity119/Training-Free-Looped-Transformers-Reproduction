#!/usr/bin/env python3
"""Rank repeated, comparable GPU inference trials by validated pairs per GPU-second."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys


def positive_integer(value):
    return type(value) is int and value > 0


def rank_trials(data):
    if not isinstance(data, dict):
        raise ValueError("expected an object")
    workload = data.get("workload_id")
    expected = data.get("expected_pairs")
    gpus = data.get("gpu_count")
    rounds = data.get("rounds", 1)
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("workload_id must identify the common workload")
    if not all(positive_integer(x) for x in (expected, gpus, rounds)):
        raise ValueError("expected_pairs, gpu_count and rounds must be positive integers")
    trials = data.get("trials")
    if not isinstance(trials, list):
        raise ValueError("expected a trials array")

    candidates = defaultdict(list)
    for index, trial in enumerate(trials):
        if not isinstance(trial, dict):
            raise ValueError(f"trials[{index}] must be an object")
        key = (trial.get("workers_per_gpu"), trial.get("batch_size"))
        if not all(positive_integer(x) for x in key):
            raise ValueError(f"trials[{index}] has invalid workers_per_gpu or batch_size")
        candidates[key].append(trial)

    ranking, excluded = [], []
    for (workers, batch), records in sorted(candidates.items()):
        candidate = {"workers_per_gpu": workers, "batch_size": batch}
        reasons = []
        seen = Counter()
        for record in records:
            number = record.get("round")
            if not positive_integer(number) or number > rounds:
                reasons.append("invalid round number")
                continue
            seen[number] += 1
            prefix = f"round {number}: "
            if record.get("status") != "ok":
                reasons.append(prefix + f"status={record.get('status')}")
                continue
            if record.get("workload_id") != workload:
                reasons.append(prefix + "different workload")
            if not positive_integer(record.get("gpu_count")) or record["gpu_count"] != gpus:
                reasons.append(prefix + "different GPU count")
            if record.get("correctness_passed") is not True:
                reasons.append(prefix + "correctness check failed or missing")
            if not positive_integer(record.get("completed_pairs")) or record["completed_pairs"] != expected:
                reasons.append(prefix + "validated pair count differs")
            seconds = record.get("wall_seconds")
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                reasons.append(prefix + "invalid wall_seconds")
            if "generated_tokens" in record:
                tokens = record["generated_tokens"]
                if type(tokens) is not int or tokens < 0:
                    reasons.append(prefix + "invalid generated_tokens")
        for number in range(1, rounds + 1):
            if seen[number] != 1:
                reasons.append(f"round {number} recorded {seen[number]} times")
        if reasons:
            excluded.append(dict(candidate, reasons=reasons))
            continue

        elapsed = math.fsum(record["wall_seconds"] for record in records)
        gpu_seconds = gpus * elapsed
        candidate.update(rounds=rounds, wall_seconds=elapsed,
                         pairs_per_gpu_second=expected * rounds / gpu_seconds)
        if all("generated_tokens" in record for record in records):
            candidate["tokens_per_gpu_second"] = sum(r["generated_tokens"] for r in records) / gpu_seconds
        ranking.append(candidate)

    ranking.sort(key=lambda c: (-c["pairs_per_gpu_second"], c["workers_per_gpu"], c["batch_size"]))
    return {"workload_id": workload, "gpu_count": gpus, "expected_pairs": expected,
            "ranking": ranking, "excluded": excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON trial manifest")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8") as src:
            result = rank_trials(json.load(src))
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(2, f"Invalid trial manifest: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["ranking"] else 2


if __name__ == "__main__":
    sys.exit(main())
