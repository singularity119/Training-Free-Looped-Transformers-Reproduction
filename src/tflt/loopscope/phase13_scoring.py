"""Frozen Phase 13 paired statistics; no extraction or gold access.

Pairs are ordered (treatment_correct, reference_correct) one-dimensional arrays.
For BBH, pass the four pairs in BBH_TASKS order. Resampling is within each
fixed task; the statistic is the equal-task macro difference.
"""
from __future__ import annotations

import math

import numpy as np

BBH_TASKS = (
    "logical_deduction_five_objects",
    "tracking_shuffled_objects_five_objects",
    "boolean_expressions",
    "date_understanding",
)
BOOTSTRAP_REPLICATES = 10_000
PERMUTATION_REPLICATES = 100_000
BOOTSTRAP_SEED = 20261102
PERMUTATION_SEED = 20261103


def exact_mcnemar(wrong_to_right: int, right_to_wrong: int) -> float:
    """Two-sided conditional binomial test on discordant pairs."""
    if min(wrong_to_right, right_to_wrong) < 0:
        raise ValueError("discordant counts must be nonnegative")
    n = wrong_to_right + right_to_wrong
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wrong_to_right, right_to_wrong) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def _differences(pairs):
    diffs = []
    for treatment, reference in pairs:
        treatment, reference = np.asarray(treatment), np.asarray(reference)
        if treatment.ndim != 1 or treatment.shape != reference.shape or not treatment.size:
            raise ValueError("each stratum requires nonempty aligned 1-D pairs")
        if not np.isin(treatment, [0, 1]).all() or not np.isin(reference, [0, 1]).all():
            raise ValueError("correctness must be binary; missing is not zero")
        diffs.append(treatment.astype(np.int64) - reference.astype(np.int64))
    if not diffs:
        raise ValueError("at least one fixed stratum is required")
    return diffs


def _bootstrap_ci(diffs):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = np.zeros(BOOTSTRAP_REPLICATES)
    for d in diffs:
        indices = rng.integers(0, len(d), size=(BOOTSTRAP_REPLICATES, len(d)))
        draws += d[indices].mean(axis=1) / len(diffs)
    return (100 * np.percentile(draws, [2.5, 97.5], method="linear")).tolist()


def _permutation(diffs):
    # Integer weights make ties exact, including unequal stratum sizes.
    denominator = math.lcm(*(len(d) for d in diffs))
    weights = [denominator // len(d) for d in diffs]
    observed = abs(sum(int(d.sum()) * w for d, w in zip(diffs, weights)))
    rng = np.random.Generator(np.random.PCG64(PERMUTATION_SEED))
    draws = np.zeros(PERMUTATION_REPLICATES, dtype=np.int64)
    for d, weight in zip(diffs, weights):
        signs = 2 * rng.integers(0, 2, size=(PERMUTATION_REPLICATES, len(d)), dtype=np.int8) - 1
        draws += (signs @ d) * weight
    exceedances = int(np.count_nonzero(np.abs(draws) >= observed))
    return (exceedances + 1) / (PERMUTATION_REPLICATES + 1), exceedances


def compare(pairs, *, method: str):
    """Return treatment-minus-reference pp, pointwise CI, flips and raw p.

    method='mcnemar' requires one stratum (GPQA or LogiQA).
    method='bbh_permutation' requires four strata in BBH_TASKS order.
    Every invocation resets the frozen independent bootstrap/permutation RNGs.
    """
    diffs = _differences(pairs)
    if method not in {"mcnemar", "bbh_permutation"}:
        raise ValueError("unknown frozen test")
    if len(diffs) != (1 if method == "mcnemar" else 4):
        raise ValueError("wrong number of fixed strata")
    strata = [{"n": len(d), "wrong_to_right": int((d == 1).sum()),
               "right_to_wrong": int((d == -1).sum()),
               "delta_pp": float(100 * d.mean())} for d in diffs]
    wr = sum(s["wrong_to_right"] for s in strata)
    rw = sum(s["right_to_wrong"] for s in strata)
    result = {
        "n": sum(len(d) for d in diffs), "strata": strata,
        "wrong_to_right": wr, "right_to_wrong": rw,
        "delta_pp": float(np.mean([s["delta_pp"] for s in strata])),
        "ci95_pp": _bootstrap_ci(diffs),
        "ci_type": "pointwise paired percentile; fixed-stratum macro",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED, "test": method,
    }
    if method == "mcnemar":
        result["p_raw"] = exact_mcnemar(wr, rw)
    else:
        result["p_raw"], result["permutation_exceedances"] = _permutation(diffs)
        result.update(permutation_replicates=PERMUTATION_REPLICATES,
                      permutation_seed=PERMUTATION_SEED,
                      permutation_add_one=True, task_order=list(BBH_TASKS))
    return result


def holm_adjust(pvalues):
    """Holm adjusted p-values in original order; caller supplies the 15-family."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must be finite probabilities")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * float(p[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()
