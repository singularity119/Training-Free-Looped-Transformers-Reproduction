"""Gold-free Phase 13-2 membership, sampling, and scalar macro aggregation.

Selection accepts only identity/question/prompt records. Demonstration answers
are confined to the existing renderer, after the current target is excluded.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import unicodedata

SEED = 20261116
BBH_TASKS = tuple(sorted(("logical_deduction_five_objects",
    "tracking_shuffled_objects_five_objects", "boolean_expressions", "date_understanding")))
FORBIDDEN_FIELDS = {"gold", "gold_letter", "answer", "target", "correct", "score",
                    "cot_content", "option_source_indices", "input_ids", "prompt"}
LOGIQA_EXCLUDED_IDS = frozenset(("logiqa2/dev/8517/row-0187", "logiqa2/dev/9433/row-0259",
    "logiqa2/dev/9493/row-0274", "logiqa2/dev/10187/row-0615",
    "logiqa2/dev/8242/row-1143", "logiqa2/dev/8164/row-1228"))


def canonical(rows):
    rows = sorted(rows, key=lambda r: r["identity"])
    if len({r["identity"] for r in rows}) != len(rows):
        raise ValueError("duplicate identity")
    return rows


def question_key(row):
    """Readable exact content comparison with Unicode/whitespace normalization."""
    question = " ".join(unicodedata.normalize("NFKC", row["question"]).split())
    choices = row.get("choices", row.get("options", []))
    return question, tuple(" ".join(unicodedata.normalize("NFKC", x).split()) for x in choices)


def sample(rows, count, rng):
    population = canonical(rows)
    if count > len(population):
        raise ValueError("insufficient calibration population")
    indices = [int(i) for i in rng.choice(len(population), size=count, replace=False)]
    draw_order = [population[i]["identity"] for i in indices]
    return canonical(population[i] for i in indices), draw_order


def split_gpqa(rows, rng):
    if len(rows) != 448:
        raise ValueError("GPQA Main population must be 448")
    chosen, draws = sample(rows, 20, rng)
    selected = {r["identity"] for r in chosen}
    return chosen, [r for r in rows if r["identity"] not in selected], draws


def select_logiqa(dev, formal):
    """Frozen six-row exclusion, then an independent PCG64 stream."""
    import numpy as np
    if len(dev) != 1569 or len(formal) != 256:
        raise ValueError("LogiQA requires official dev1569 and unchanged formal256")
    formal_questions = {question_key(r) for r in formal}
    overlaps = {r["identity"] for r in dev if question_key(r) in formal_questions}
    if overlaps != LOGIQA_EXCLUDED_IDS:
        raise ValueError("LogiQA content overlap differs from frozen six-row exclusion")
    eligible = canonical(r for r in dev if r["identity"] not in overlaps)
    selected, draws = sample(eligible, 256, np.random.Generator(np.random.PCG64(SEED)))
    return selected, {"source_count": 1569, "candidate_count": len(eligible),
        "selected_count": 256, "seed": SEED, "rng_scope": "independent LogiQA-only stream",
        "source_identities": [r["identity"] for r in canonical(dev)],
        "excluded_identities": sorted(overlaps),
        "candidate_identities": [r["identity"] for r in eligible],
        "draw_order": draws, "selected_identities": [r["identity"] for r in selected]}


def select_bbh(rows, formal, demos, rng):
    """Exclude formal identities, duplicate formal questions, and CoT questions."""
    selected, evidence = [], {}
    for task in BBH_TASKS:
        source = [r for r in rows if r["task"] == task]
        frozen = [r for r in formal if r["task"] == task]
        if len(source) != 250 or len(frozen) != 64:
            raise ValueError("BBH requires 250 source / 64 formal per task")
        formal_ids = {r["identity"] for r in frozen}
        excluded_questions = {question_key(r) for r in frozen + demos[task]}
        eligible = [r for r in source if r["identity"] not in formal_ids
                    and question_key(r) not in excluded_questions]
        chosen, draws = sample(eligible, 5, rng)
        selected.extend(chosen)
        evidence[task] = {"source_count": len(source), "formal_count": len(frozen),
            "eligible_count": len(eligible), "excluded_identities": [r["identity"] for r in source
                if r not in eligible], "draw_order": draws,
            "selected_identities": [r["identity"] for r in chosen]}
    return selected, evidence


def verify_manifests(calibration, formal, expected_calibration, expected_formal):
    for role, rows, expected in (("calibration", calibration, expected_calibration),
                                 ("formal", formal, expected_formal)):
        canonical(rows)
        counts = dict(Counter(r["benchmark"] for r in rows))
        if counts != expected:
            raise ValueError(f"{role} counts differ: {counts}")
        for row in rows:
            if FORBIDDEN_FIELDS.intersection(row):
                raise ValueError(f"label-bearing/old-tokenizer fields: {row['identity']}")
            if row["identity"] in row.get("fewshot_sample_ids", []):
                raise ValueError("target is its own demonstration")
            if not row.get("user_message"):
                raise ValueError("missing user message")
    overlap = {r["identity"] for r in calibration} & {r["identity"] for r in formal}
    if overlap:
        raise ValueError(f"calibration/formal identity overlap: {sorted(overlap)}")
    # MMLU validation may be formal demonstrations, but never formal targets.
    by_question = defaultdict(list)
    for row in formal:
        by_question[(row["benchmark"], question_key(row))].append(row["identity"])
    content_overlap = [{"calibration": row["identity"], "formal": by_question[key]}
        for row in calibration if (key := (row["benchmark"], question_key(row))) in by_question]
    if content_overlap:
        raise ValueError(f"calibration/formal question overlap: {content_overlap}")
    return {"calibration_counts": expected_calibration, "formal_counts": expected_formal,
            "identity_overlap": 0, "normalized_question_overlap": 0,
            "target_gold_in_records": False, "old_token_ids_retained": False}


def scalar_macro(rows, values, strata):
    """Mean per-question scalars within strata, then benchmarks equally.

    `strata` is the frozen mapping benchmark -> complete expected stratum list.
    Missing strata are not silently reweighted; raises before any mean is used.
    """
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["benchmark"], row["stratum"])].append(float(values[row["identity"]]))
    expected = {(b, s) for b, ss in strata.items() for s in ss}
    if set(buckets) != expected:
        raise ValueError("missing/unexpected stratum: combined estimate is not estimable")
    per_benchmark = {b: sum(sum(buckets[b, s]) / len(buckets[b, s]) for s in ss) / len(ss)
                     for b, ss in strata.items()}
    return per_benchmark, sum(per_benchmark.values()) / len(per_benchmark)
