#!/usr/bin/env python3
"""Measure a candidate grid on the same GPU allocation, then rank the trials."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from itertools import product

from rank_trials import rank_trials


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def first_axis(start, end):
    values = {start, end}
    value = start * 2
    while value < end:
        values.add(value)
        value *= 2
    return sorted(values)


def next_axis(values, best, cap):
    """Extend a winning upper edge and refine the gaps adjacent to the winner."""
    i = values.index(best)
    extra = set()
    if i and best - values[i-1] > 1:
        extra.add((best + values[i-1]) // 2)
    if i+1 < len(values) and values[i+1] - best > 1:
        extra.add((best + values[i+1]) // 2)
    if best == values[-1] and best < cap:
        extra.add(min(2*best, cap))
    return sorted(set(values) | extra)


def measure_stage(args, root, command, configs, report):
    excluded = set()
    for turn in range(args.rounds):
        offset = turn % len(configs)
        for workers, batch in configs[offset:] + configs[:offset]:
            if (workers, batch) in excluded:
                continue
            directory = root / f"round-{turn+1}-w{workers}-b{batch}"
            directory.mkdir()
            output = directory / "measurement.json"
            env = dict(os.environ, WORKERS_PER_GPU=str(workers), BATCH_SIZE=str(batch),
                       TRIAL_RESULT=str(output), TRIAL_ROUND=str(turn+1))
            row = dict(workers_per_gpu=workers, batch_size=batch, round=turn+1)
            with (directory / "trial.log").open("w") as log:
                proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode == 0:
                measured = json.loads(output.read_text())
                for field in ("workload_id", "gpu_count", "completed_pairs", "wall_seconds",
                              "correctness_passed", "workers_per_gpu", "batch_size"):
                    if field not in measured:
                        raise ValueError(f"{output}: missing {field}")
                if (workers, batch) != (measured["workers_per_gpu"], measured["batch_size"]):
                    raise ValueError(f"{output}: measured settings differ from request")
                row.update({k:v for k,v in measured.items() if k not in ("round", "status")},status="ok")
            else:
                row.update(status={42:"oom",43:"mismatch"}.get(proc.returncode,"error"),exit_code=proc.returncode)
                excluded.add((workers, batch))
            report['trials'].append(row)
            save(root/"trials.json", report)
            if row["status"] == "error":
                print(f"Trial adapter failed. See {directory/'trial.log'}",file=sys.stderr)
                raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh tuning result directory")
    parser.add_argument("--workload-id", required=True)
    parser.add_argument("--expected-pairs", required=True, type=positive)
    parser.add_argument("--gpu-count", type=positive, default=1)
    parser.add_argument("--workers", nargs="+", type=positive)
    parser.add_argument("--batches", nargs="+", type=positive)
    parser.add_argument("--baseline", nargs=2, type=positive, metavar=("WORKERS","BATCH"),
                        help="observed comparable production configuration and search floor")
    parser.add_argument("--max-workers", type=positive, help="adaptive worker search ceiling")
    parser.add_argument("--max-batch", type=positive, help="adaptive batch search ceiling")
    parser.add_argument("--rounds", type=positive, default=1)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not args.workload_id.strip():
        parser.error("provide a workload identity and a trial adapter command after --")
    fixed = args.workers is not None or args.batches is not None
    if fixed:
        if not args.workers or not args.batches or args.baseline or args.max_workers or args.max_batch:
            parser.error("use --workers and --batches together, or use adaptive search options")
        workers, batches = args.workers, args.batches
        if len(set(workers)) != len(workers) or len(set(batches)) != len(batches):
            parser.error("worker counts and batch sizes must each be unique")
    else:
        w, b = args.baseline or (1, 1)
        max_workers = args.max_workers or max(16, 4*w)
        max_batch = args.max_batch or max(8, 4*b)
        if w > max_workers or b > max_batch:
            parser.error("search ceilings must include the baseline")
        workers = first_axis(w, min(max_workers, max(8, 2*w)))
        batches = first_axis(b, min(max_batch, max(4, 2*b)))
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    trials = []
    report = dict(workload_id=args.workload_id, expected_pairs=args.expected_pairs,
                  gpu_count=args.gpu_count, rounds=args.rounds, trials=trials)
    if not fixed:
        report["search"] = dict(mode="adaptive", historical_baseline=args.baseline,
                                start=[w,b], max_workers=max_workers, max_batch=max_batch)
    measured = set()
    while True:
        configs = [pair for pair in product(workers, batches) if pair not in measured]
        if not configs:
            break
        measure_stage(args, root, command, configs, report)
        measured.update(configs)
        result = rank_trials(report)
        if not result["ranking"]:
            save(root/"ranking.json", result)
            return 2
        if fixed:
            break
        best = result["ranking"][0]
        workers = next_axis(workers, best["workers_per_gpu"], max_workers)
        batches = next_axis(batches, best["batch_size"], max_batch)
    save(root/"ranking.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
