"""Frozen Phase 12 paired statistics, consuming already sealed/scored records.

This module never performs extraction or loads gold. Positive differences mean
the first (C2/F3) arm is more accurate. Binary paired bootstrap is implemented
by the equivalent multinomial law for {-1, 0, +1} differences. BBH label swaps
use the equivalent independent Binomial(discordant_n, 1/2) law within each task.
The task set is fixed; BBH tasks themselves are never resampled.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS = ("native", "loop_k2", "current_t_k2_l05", "loop_k3", "fixed_t0_k3_l09")
BENCHMARKS = ("logiqa2", "math500", "bbh")
COUNTS = {"logiqa2": 1572, "math500": 500, "bbh": 6511}
COMPARISONS = (("C2-Native", CELLS[2], CELLS[0]),
               ("C2-LoopK2", CELLS[2], CELLS[1]),
               ("F3-Native", CELLS[4], CELLS[0]),
               ("F3-LoopK3", CELLS[4], CELLS[3]))
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261026
PERMUTATION_DRAWS = 100000
PERMUTATION_SEED = 20261027


def exact_mcnemar(wrong_to_right, right_to_wrong):
    """Two-sided conditional exact binomial test; arguments follow arm-baseline."""
    b, c = int(wrong_to_right), int(right_to_wrong)
    if b < 0 or c < 0:
        raise ValueError("Negative discordance count")
    n = b + c
    if n == 0:
        return 1.0
    numerator = 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, numerator / (1 << n))


def holm_adjust(p_values):
    """Return Holm step-down adjusted p-values in the original order."""
    p_values = list(p_values)
    if not p_values or any(not math.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be a nonempty finite [0,1] family")
    order = sorted(range(len(p_values)), key=lambda i: (p_values[i], i))
    adjusted = [None] * len(order)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def paired_difference_statistics(task_pairs, *, macro, bootstrap_draws=BOOTSTRAP_DRAWS,
                                permutation_draws=PERMUTATION_DRAWS,
                                bootstrap_seed=BOOTSTRAP_SEED,
                                permutation_seed=PERMUTATION_SEED):
    """task_pairs maps task -> sequence of (candidate_correct, comparator_correct).

    For a non-macro benchmark there must be a single pooled task. Seeds restart
    per comparison, with sorted task order; PCG64 and collapsed binary sampling
    are recorded explicitly for repeatability. CIs are pointwise percentile CIs.
    """
    if not task_pairs or (not macro and len(task_pairs) != 1):
        raise ValueError("Non-macro statistics require one pooled task")
    if bootstrap_draws <= 0 or permutation_draws <= 0:
        raise ValueError("Simulation counts must be positive")
    rng_boot = np.random.default_rng(bootstrap_seed)
    rng_perm = np.random.default_rng(permutation_seed)
    bootstrap = np.zeros(bootstrap_draws, dtype=np.float64)
    permutation = np.zeros(permutation_draws, dtype=np.float64) if macro else None
    point = 0.0
    totals = dict(n=0, wrong_to_right=0, right_to_wrong=0, both_correct=0, both_wrong=0)
    for task in sorted(task_pairs):
        pairs = list(task_pairs[task])
        if not pairs or any(a not in (False, True, 0, 1) or b not in (False, True, 0, 1)
                            for a, b in pairs):
            raise ValueError("Every task requires nonempty binary paired correctness")
        n = len(pairs)
        gain = sum(bool(a) and not bool(b) for a, b in pairs)
        loss = sum(not bool(a) and bool(b) for a, b in pairs)
        same_right = sum(bool(a) and bool(b) for a, b in pairs)
        totals["n"] += n
        totals["wrong_to_right"] += gain
        totals["right_to_wrong"] += loss
        totals["both_correct"] += same_right
        totals["both_wrong"] += n - gain - loss - same_right
        point += (gain - loss) / n
        counts = rng_boot.multinomial(n, [gain / n, loss / n, (n - gain - loss) / n],
                                      size=bootstrap_draws)
        bootstrap += (counts[:, 0] - counts[:, 1]) / n
        if macro:
            discordant = gain + loss
            swaps = rng_perm.binomial(discordant, 0.5, size=permutation_draws)
            permutation += (2 * swaps - discordant) / n
    divisor = len(task_pairs) if macro else 1
    point /= divisor
    bootstrap /= divisor
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975], method="linear")
    if macro:
        permutation /= divisor
        # Floating summation can differ at an exact discrete tie. A tolerance
        # far below one possible sample contribution preserves inclusive ties.
        extreme = int(np.count_nonzero(np.abs(permutation) >= abs(point) - 1e-12))
        p = (extreme + 1) / (permutation_draws + 1)
        test = "within-task paired-label-swap Monte Carlo macro; plus-one"
    else:
        extreme = None
        p = exact_mcnemar(totals["wrong_to_right"], totals["right_to_wrong"])
        test = "two-sided exact McNemar"
    return dict(totals, task_n=len(task_pairs), delta=point, delta_pp=100 * point,
                ci_low= float(ci_low), ci_high=float(ci_high),
                ci_low_pp=100 * float(ci_low), ci_high_pp=100 * float(ci_high),
                ci_type="paired pointwise 95% percentile, linear quantile",
                bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
                p_raw=p, test=test, permutation_draws=permutation_draws if macro else None,
                permutation_seed=permutation_seed if macro else None,
                permutation_extreme_n=extreme,
                rng="numpy.default_rng PCG64; seed reset per comparison; sorted task order",
                sampling="paired {-1,0,+1} multinomial bootstrap; binomial discordant swaps")


def compute(records, *, correct_key="correct", expected_counts=None,
            expected_bbh_tasks=27, bootstrap_draws=BOOTSTRAP_DRAWS,
            permutation_draws=PERMUTATION_DRAWS):
    """Validate full panel membership and compute 15 cells and all 12 tests.

    Required record keys: identity, benchmark, task, cell_key, and correct_key.
    Production defaults enforce the frozen full denominators and 27 BBH tasks.
    expected_counts/task overrides exist only for small synthetic verification.
    """
    expected_counts = COUNTS if expected_counts is None else expected_counts
    indexed = defaultdict(dict)
    for row in records:
        bench, cell, identity = row["benchmark"], row["cell_key"], row["identity"]
        if bench not in BENCHMARKS or cell not in CELLS:
            raise ValueError("Unknown benchmark/cell")
        if identity in indexed[(bench, cell)]:
            raise ValueError("Duplicate identity+cell")
        if type(row[correct_key]) not in (bool, int) or row[correct_key] not in (0, 1):
            raise ValueError("Correctness must be binary bool/int")
        if not isinstance(row["task"], str) or not row["task"]:
            raise ValueError("Missing task identity")
        indexed[(bench, cell)][identity] = row
    summaries, task_summaries, comparisons = [], [], []
    for bench in BENCHMARKS:
        reference = indexed[(bench, CELLS[0])]
        if len(reference) != expected_counts[bench]:
            raise ValueError(f"Wrong full denominator for {bench}: {len(reference)}")
        task_by_identity = {identity: row["task"] for identity, row in reference.items()}
        tasks = sorted(set(task_by_identity.values()))
        if bench == "bbh" and len(tasks) != expected_bbh_tasks:
            raise ValueError(f"Expected {expected_bbh_tasks} fixed BBH tasks, got {len(tasks)}")
        for cell in CELLS:
            panel = indexed[(bench, cell)]
            if set(panel) != set(reference):
                raise ValueError(f"Unpaired or incomplete full membership: {bench}/{cell}")
            if any(panel[i]["task"] != task_by_identity[i] for i in reference):
                raise ValueError("Task membership drift between cells")
            correct = sum(row[correct_key] for row in panel.values())
            task_accs = []
            for task in tasks:
                subset = [r for r in panel.values() if r["task"] == task]
                task_correct = sum(r[correct_key] for r in subset)
                task_accs.append(task_correct / len(subset))
                task_summaries.append(dict(benchmark=bench, task=task, cell_key=cell,
                                           n=len(subset), correct=task_correct,
                                           accuracy=task_correct / len(subset)))
            micro = correct / len(panel)
            primary = sum(task_accs) / len(task_accs) if bench == "bbh" else micro
            summaries.append(dict(benchmark=bench, cell_key=cell, n=len(panel),
                                  correct=correct, accuracy=primary, micro_accuracy=micro,
                                  estimand="27-file equal macro" if bench == "bbh" else "accuracy",
                                  task_n=len(tasks)))
        for label, candidate, comparator in COMPARISONS:
            a, b = indexed[(bench, candidate)], indexed[(bench, comparator)]
            pairs = defaultdict(list)
            for identity in sorted(reference):
                task = task_by_identity[identity] if bench == "bbh" else "__pooled__"
                pairs[task].append((a[identity][correct_key], b[identity][correct_key]))
            result = paired_difference_statistics(pairs, macro=bench == "bbh",
                        bootstrap_draws=bootstrap_draws, permutation_draws=permutation_draws)
            comparisons.append(dict(benchmark=bench, comparison=label,
                                    candidate_cell=candidate, comparator_cell=comparator,
                                    **result))
    if len(comparisons) != 12:
        raise ValueError("Frozen family must contain all 12 tests")
    adjusted = holm_adjust(row["p_raw"] for row in comparisons)
    for row, p in zip(comparisons, adjusted):
        row.update(p_holm=p, significant_holm_005=p <= 0.05, holm_family_n=12)
    return dict(correctness_field=correct_key, alpha=0.05,
                summaries=summaries, task_summaries=task_summaries, comparisons=comparisons,
                numpy_version=np.__version__)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--scored-jsonl", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--correct-key", default="correct")
    args = parser.parse_args()
    with args.scored_jsonl.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    result = compute(rows, correct_key=args.correct_key)
    with Path(str(args.output_prefix) + ".json").open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
    for name in ("summaries", "task_summaries", "comparisons"):
        with Path(str(args.output_prefix) + "_" + name + ".csv").open("x", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result[name][0]))
            writer.writeheader()
            writer.writerows(result[name])
    print(json.dumps(dict(comparisons=len(result["comparisons"]), output_prefix=str(args.output_prefix))))


if __name__ == "__main__":
    main()
