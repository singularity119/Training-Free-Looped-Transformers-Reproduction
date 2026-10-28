"""Outcome-blind reduced followup population, preserving original response IDs.

This user-selected exploratory subsample is a separate scientific population
from the original three-benchmark42915 records and the five-benchmark160370
plan. Old complete raw outside this population remains an archival extra.
"""
from __future__ import annotations

from collections import Counter
import random

from .phase12_followup_acquisition import (
    BENCHMARKS, CELLS, COUNTS, SEED, benchmark_name, key, max_new_tokens,
    require, selected_cells, validate_inputs,
)

SCHEMA = "loopscope.phase12.followup.population.v1"
SELECTION_SEED = 20261029
SOURCE_UNIVERSE_N = 30184
EXPECTED_N = 17035
SELECTED_COUNTS = {"autologi": 1000, "aime2025": 30, "zebralogic": 1000,
                   "livecodebench": 167, "supergpqa": 1000}
ROLLOUTS = {"autologi": 1, "aime2025": 8, "zebralogic": 1,
            "livecodebench": 1, "supergpqa": 1}
BENCHMARK_SEEDS = {benchmark: SELECTION_SEED + ordinal * 1000003
                   for ordinal, benchmark in enumerate(BENCHMARKS)}
RATIONALE = (
    "Uniform random sampling without replacement of 1000 AutoLogi and 1000 "
    "SuperGPQA original identities, with separate benchmark RNG seeds. "
    "AIME30, Zebra1000 and LCB167 membership stays complete. Restore original "
    "canonical order after selection. Selection uses only original indices, "
    "never prior completion status, predictions, extraction, gold or scores."
)
EXTRAS_POLICY = "Retain every complete old raw; reuse selected intersection; archive outside-plan extras without rerun or main-score inclusion."
SEED_RULE = "20261026+64*original_canonical_index+rollout_index; paired across five cells"
AIME_METRIC = "Mean accuracy across 8 independent responses per each of 30 questions; correct_count/240 per cell, not pass@8 or majority vote"
REPORT_ALIGNMENT = "AIME8 is a user revision from report-aligned64; other n=1 and Auto/Super subsamples are this experiment's choices, not official full-suite settings"


def _selected_indices():
    selected, start = [], 0
    for benchmark in BENCHMARKS:
        indices = list(range(start, start + COUNTS[benchmark]))
        if SELECTED_COUNTS[benchmark] != len(indices):
            indices = sorted(random.Random(BENCHMARK_SEEDS[benchmark]).sample(
                indices, SELECTED_COUNTS[benchmark]))
        selected.extend(indices)
        start += COUNTS[benchmark]
    return selected


def _benchmark_for_index(index):
    start = 0
    for benchmark in BENCHMARKS:
        if start <= index < start + COUNTS[benchmark]:
            return benchmark
        start += COUNTS[benchmark]
    raise ValueError("selected canonical index outside the original universe")


def build_plan(rows, seed=SELECTION_SEED):
    """Choose independently of outcomes; rows must be the complete original order."""
    require(type(seed) is int and seed == SELECTION_SEED,
            "reduced-population selection seed is frozen at20261029")
    validate_inputs(rows)
    indices = _selected_indices()
    plan = {
        "schema": SCHEMA,
        "scientific_scope": "USER_REDUCED_EXPLORATORY_SUBSAMPLE",
        "selection_seed": seed,
        "benchmark_seeds": dict(BENCHMARK_SEEDS),
        "rng": "Python random.Random integer seed; sample without replacement per benchmark",
        "source_universe_n": SOURCE_UNIVERSE_N,
        "source_counts": dict(COUNTS),
        "selected_counts": dict(SELECTED_COUNTS),
        "rollouts_per_question": dict(ROLLOUTS),
        "selected_indices": indices,
        "selected_identities": [rows[index]["identity"] for index in indices],
        "selected_questions_n": sum(SELECTED_COUNTS.values()),
        "records_per_cell": EXPECTED_N // len(CELLS),
        "expected_n": EXPECTED_N,
        "cell_keys": list(CELLS),
        "seed_rule": SEED_RULE,
        "aime_metric": AIME_METRIC,
        "report_alignment": REPORT_ALIGNMENT,
        "sampling_rationale": RATIONALE,
        "extras_policy": EXTRAS_POLICY,
        "target_gold_loaded": False,
    }
    validate_plan(plan, rows)
    return plan


def validate_plan(plan, rows=None):
    """Check the frozen population, and compare complete selected IDs when given rows."""
    require(isinstance(plan, dict) and plan.get("schema") == SCHEMA,
            "invalid reduced-population plan schema")
    require(plan.get("selection_seed") == SELECTION_SEED
            and type(plan.get("selection_seed")) is int
            and plan.get("benchmark_seeds") == BENCHMARK_SEEDS,
            "reduced-population sampling seed differs")
    require(plan.get("source_universe_n") == SOURCE_UNIVERSE_N
            and plan.get("source_counts") == COUNTS, "original source universe differs")
    require(plan.get("selected_counts") == SELECTED_COUNTS
            and plan.get("rollouts_per_question") == ROLLOUTS,
            "reduced counts or rollout multiplicities differ")
    require(plan.get("expected_n") == EXPECTED_N
            and plan.get("records_per_cell") == EXPECTED_N // len(CELLS)
            and plan.get("selected_questions_n") == sum(SELECTED_COUNTS.values())
            and plan.get("cell_keys") == list(CELLS), "reduced matrix denominator differs")
    indices, identities = plan.get("selected_indices"), plan.get("selected_identities")
    require(isinstance(indices, list) and all(type(index) is int for index in indices)
            and indices == _selected_indices(), "selected indices differ from blind uniform sample")
    require(isinstance(identities, list) and len(identities) == len(indices)
            and all(isinstance(identity, str) and identity for identity in identities)
            and len(identities) == len(set(identities)), "selected identity list is incomplete or repeated")
    require(dict(Counter(_benchmark_for_index(index) for index in indices)) == SELECTED_COUNTS,
            "selected benchmark membership differs")
    require(plan.get("scientific_scope") == "USER_REDUCED_EXPLORATORY_SUBSAMPLE"
            and plan.get("target_gold_loaded") is False,
            "reduced scientific scope or outcome barrier differs")
    require(plan.get("seed_rule") == SEED_RULE and plan.get("aime_metric") == AIME_METRIC
            and plan.get("report_alignment") == REPORT_ALIGNMENT,
            "reduced seed, metric or report-alignment declaration differs")
    require(plan.get("sampling_rationale") == RATIONALE and plan.get("extras_policy") == EXTRAS_POLICY,
            "blind sampling or old-raw retention policy differs")
    if rows is not None:
        validate_inputs(rows)
        require(len(rows) == SOURCE_UNIVERSE_N, "complete original inputs are required")
        require(identities == [rows[index]["identity"] for index in indices],
                "selected identity and original canonical index do not agree")
    return plan


def schedule_for_plan(rows, plan):
    """Plan the reduced matrix without renumbering any original sample or seed."""
    validate_plan(plan, rows)
    cells = selected_cells()
    expected = []
    for index in plan["selected_indices"]:
        row = rows[index]
        benchmark = benchmark_name(row)
        for cell_key in CELLS:
            for rollout_index in range(ROLLOUTS[benchmark]):
                expected.append({
                    "identity": row["identity"], "canonical_index": index,
                    "benchmark": benchmark, "task": row["task"], "cell_key": cell_key,
                    "cell_id": cells[cell_key]["cell_id"], "rollout_index": rollout_index,
                    "rollout_id": row["identity"] + f"/rollout-{rollout_index:03d}",
                    "seed": SEED + 64 * index + rollout_index,
                    "max_new_tokens": max_new_tokens(benchmark),
                })
    require(len(expected) == EXPECTED_N
            and len({key(item) for item in expected}) == EXPECTED_N,
            "reduced response matrix repeats or omits identities")
    return expected


def validate_expected(inputs, expected, plan):
    """Validate the complete revised matrix independently of B's old64 validator.

    Returns selected input rows by source identity, for blind extraction only.
    Complete old responses outside this matrix belong in the archive, not here.
    """
    require(isinstance(expected, list), "expected schedule must be an explicit list")
    authoritative = schedule_for_plan(inputs, plan)
    require(expected == authoritative,
            "expected schedule differs from the complete frozen reduced matrix")
    return {inputs[index]["identity"]: inputs[index] for index in plan["selected_indices"]}
