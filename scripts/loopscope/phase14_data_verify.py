#!/usr/bin/env python3
"""Independent persisted-output verification; stdout is aggregate-only."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import importlib.util
import json
from pathlib import Path

from phase14_data import ordered_parallel_batches

_core_path = Path(__file__).resolve().parents[2] / "src/tflt/loopscope/phase14_data.py"
_spec = importlib.util.spec_from_file_location("phase14_data_core", _core_path)
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
GPQAMatcher = _core.GPQAMatcher
budget_prefix = _core.budget_prefix
field_failures = _core.field_failures
normalize_text = _core.normalize_text
row_identity = _core.row_identity
stratified_split = _core.stratified_split
tokenize_record = _core.tokenize_record
validate_gpqa_pool = _core.validate_gpqa_pool

_worker_matcher = None
_worker_vocabulary_size = None
_worker_eos_id = None


def require(condition, code):
    if not condition:
        raise ValueError(code)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def quantiles(values):
    import numpy as np
    if not values:
        return {"count": 0, "sum": 0}
    return {"count": len(values), "sum": sum(values), "min": min(values), "max": max(values),
            **{str(q): float(np.quantile(values, q)) for q in (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}}


def initialize_verify_worker(tokenizer_root, questions):
    """Load a private matcher and tokenizer metadata, never model weights."""
    global _worker_matcher, _worker_vocabulary_size, _worker_eos_id
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_root, local_files_only=True, trust_remote_code=False)
        _worker_vocabulary_size = len(tokenizer)
        _worker_eos_id = tokenizer.eos_token_id
        _worker_matcher = GPQAMatcher(questions)
    except Exception:
        raise RuntimeError("VERIFY_WORKER_INITIALIZATION_FAILED") from None


def verify_row(row, matcher, vocabulary_size, eos_id):
    """Independent per-row validation; global order/uniqueness stays in parent."""
    require(not any(field_failures(row).values()), "VERIFY_ELIGIBLE_FIELD_FAILURE")
    question = normalize_text(row["question"])
    require(not any(matcher.matches(row).values()), "VERIFY_GPQA_REMAINS")
    ids, labels, attention = row["input_ids"], row["labels"], row["attention_mask"]
    total, supervised = row["total_tokens"], row["supervised_tokens"]
    start, end = row["prompt_tokens"], row["supervised_end"]
    require(total == len(ids) == len(labels) == len(attention), "VERIFY_TOKEN_ARRAY_LENGTH_MISMATCH")
    require(0 < start < end <= total and supervised == end - start, "VERIFY_MASK_BOUNDARY_MISMATCH")
    require(all(value == 1 for value in attention), "VERIFY_ATTENTION_OR_PADDING_MISMATCH")
    require(all(value == -100 for value in labels[:start]) and
            all(value == -100 for value in labels[end:]) and labels[start:end] == ids[start:end],
            "VERIFY_CE_MASK_MISMATCH")
    require(ids[end - 1] == eos_id, "VERIFY_TERMINATOR_MISMATCH")
    require(all(isinstance(value, int) and 0 <= value < vocabulary_size for value in ids),
            "VERIFY_TOKEN_ID_RANGE_MISMATCH")
    return {"row": row, "normalized_question": question}


def verify_batch(rows):
    try:
        return [verify_row(row, _worker_matcher, _worker_vocabulary_size, _worker_eos_id)
                for row in rows]
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("VERIFY_"):
            raise ValueError(str(exc)) from None
        raise RuntimeError("VERIFY_WORKER_ROW_PROCESSING_FAILED") from None


def validated_batches(row_batches, tokenizer_root, questions, workers=1):
    return ordered_parallel_batches(row_batches, workers, initialize_verify_worker,
                                    (tokenizer_root, questions), verify_batch)


def verify(config):
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    output = Path(config["output_root"])
    summary = read_json(output / "summary.json")
    expected_rows = config.get("expected_rows", 1_253_230)
    maximum = config.get("max_length", 8192)
    revision = config["source_revision"]
    require(summary["input_rows"] == expected_rows, "VERIFY_SOURCE_COUNT_MISMATCH")
    pool = read_json(config["gpqa_path"])
    require(all(set(row) == {"identity", "question", "choices"} for row in pool),
            "VERIFY_GPQA_PROJECTION_MISMATCH")
    questions, gpqa_summary = validate_gpqa_pool(pool)
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_root"], local_files_only=True)
    source_seen = np.zeros(expected_rows, dtype=np.bool_)
    normalized_questions, id_to_question = set(), {}
    first_rows, last_rows = [], deque(maxlen=32)
    metadata, total_lengths, supervised_lengths = [], [], []
    eligible_count, last_number = 0, -1
    curves = {str(limit): {"samples": 0, "total_tokens": 0, "supervised_tokens": 0}
              for limit in (4096, 8192, 16384)}
    parquet = pq.ParquetFile(output / "eligible.parquet")
    row_batches = (batch.to_pylist() for batch in parquet.iter_batches(batch_size=64))
    for batch in validated_batches(row_batches, config["tokenizer_root"], questions,
                                   workers=config.get("verify_workers", 1)):
        for checked_row in batch:
            row = checked_row["row"]
            number = row["row_number"]
            require(isinstance(number, int) and 0 <= number < expected_rows,
                    "VERIFY_SOURCE_ROW_OUT_OF_RANGE")
            require(number > last_number and not source_seen[number], "VERIFY_SOURCE_ORDER_OR_DUPLICATE")
            last_number = number
            source_seen[number] = True
            require(row["id"] == row_identity(revision, number), "VERIFY_ELIGIBLE_IDENTITY_MISMATCH")
            question = checked_row["normalized_question"]
            require(question not in normalized_questions, "VERIFY_DUPLICATE_NORMALIZED_QUESTION")
            normalized_questions.add(question)
            total, supervised = row["total_tokens"], row["supervised_tokens"]
            eligible_count += 1
            total_lengths.append(total)
            supervised_lengths.append(supervised)
            for limit, counts in curves.items():
                if total <= int(limit):
                    counts["samples"] += 1
                    counts["total_tokens"] += total
                    counts["supervised_tokens"] += supervised
            if total <= maximum:
                metadata.append({key: row[key] for key in
                                 ("id", "row_number", "subject", "source", "total_tokens", "supervised_tokens")})
                id_to_question[row["id"]] = question
            if len(first_rows) < 32:
                first_rows.append(row)
            last_rows.append(row)

    removed_counts = Counter()
    with open(output / "removed.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            require(set(row) == {"id", "row_number", "reason"}, "VERIFY_REMOVED_SCHEMA_MISMATCH")
            number = row["row_number"]
            require(isinstance(number, int) and 0 <= number < expected_rows,
                    "VERIFY_REMOVED_ROW_OUT_OF_RANGE")
            require(not source_seen[number], "VERIFY_REMOVED_DUPLICATE_OR_OVERLAP")
            source_seen[number] = True
            require(row["id"] == row_identity(revision, number), "VERIFY_REMOVED_IDENTITY_MISMATCH")
            require(isinstance(row["reason"], str) and row["reason"] in summary["first_failure"],
                    "VERIFY_REMOVED_REASON_MISMATCH")
            removed_counts[row["reason"]] += 1
    require(bool(source_seen.all()), "VERIFY_SOURCE_IDENTITY_COVERAGE_GAP")
    require(eligible_count == summary["eligible_before_length"], "VERIFY_ELIGIBLE_COUNT_MISMATCH")
    require(len(metadata) == summary["eligible_within_length"], "VERIFY_LENGTH_COUNT_MISMATCH")
    require(all(summary["first_failure"].get(key, 0) == removed_counts[key]
                for key in set(summary["first_failure"]) | set(removed_counts)),
            "VERIFY_REMOVAL_COUNTS_MISMATCH")
    require(eligible_count + sum(removed_counts.values()) == expected_rows, "VERIFY_COUNT_CONSERVATION_FAILURE")
    require(curves == summary["length_curves"], "VERIFY_LENGTH_CURVES_MISMATCH")

    # Fresh actual tokenization over deterministic endpoint coverage, not a text preview.
    checked = set()
    for row in first_rows + list(last_rows):
        if row["id"] in checked:
            continue
        computed = tokenize_record(tokenizer, row)
        require(all(computed[key] == row[key] for key in computed), "VERIFY_RETOKENIZATION_MISMATCH")
        checked.add(row["id"])
    train, dev, split = stratified_split(metadata, dev_size=config.get("dev_size", 1500))
    prefix, budget = budget_prefix(train, target=config.get("target_tokens", 32_000_000))
    expected_lists = {"train_ids.json": [row["id"] for row in train],
                      "dev_ids.json": [row["id"] for row in dev],
                      "prefix32m_ids.json": [row["id"] for row in prefix],
                      "calibration128_ids.json": [row["id"] for row in train[:128]]}
    for filename, expected in expected_lists.items():
        require(read_json(output / filename) == expected, "VERIFY_MEMBERSHIP_OR_ORDER_MISMATCH")
    train_questions = {id_to_question[row["id"]] for row in train}
    dev_questions = {id_to_question[row["id"]] for row in dev}
    require(not train_questions.intersection(dev_questions), "VERIFY_TRAIN_DEV_QUESTION_OVERLAP")
    require(split == summary["split"], "VERIFY_SPLIT_SUMMARY_MISMATCH")
    require(budget == summary["budget"], "VERIFY_BUDGET_SUMMARY_MISMATCH")
    result = {"status": "VERIFIED", "from_persisted_output": True,
              "input_rows": expected_rows, "source_identities_covered": int(source_seen.sum()),
              "eligible_before_length": eligible_count, "eligible_within_length": len(metadata),
              "removed_rows": sum(removed_counts.values()), "first_failure": dict(removed_counts),
              "gpqa_pool": gpqa_summary, "gpqa_remaining": 0, "normalized_question_duplicates": 0,
              "train_dev_normalized_question_intersection": 0,
              "all_eligible_mask_checks": eligible_count, "retokenized_endpoint_records": len(checked),
              "length_curves": curves, "split": split, "budget": budget,
              "token_stats": {"total": quantiles(total_lengths), "supervised": quantiles(supervised_lengths)},
              "limitations": ["Mechanical exact-question and full-question-substring exclusion only",
                              "Main448 coverage only; no semantic contamination or answer-quality claim",
                              "Full retokenization checked on deterministic first/last 32 records only"]}
    with open(output / "verification.json", "x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary-only", action="store_true", required=True)
    parser.add_argument("--from-persisted-output", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        result = verify(read_json(args.config))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        # Never include third-party exception messages or tracebacks: they may
        # contain actual source text, tokenizer fragments, or signed URLs.
        code = str(exc) if isinstance(exc, ValueError) and str(exc).startswith("VERIFY_") else type(exc).__name__
        print(json.dumps({"stage": "verify", "status": "ERROR", "error_category": code}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
