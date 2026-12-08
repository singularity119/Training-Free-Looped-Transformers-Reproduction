#!/usr/bin/env python3
"""Phase 14 remote CPU source inspection and data producer; aggregate logs only."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

CORE = Path(__file__).resolve().parents[2] / "src/tflt/loopscope/phase14_data.py"
spec = importlib.util.spec_from_file_location("phase14_data_core", CORE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

_worker_matcher = None
_worker_tokenizer = None
_token_error_codes = frozenset((
    "INVALID_RENDER_FIELDS", "TOKENIZER_TERMINATOR_UNAVAILABLE",
    "CHAT_ASSISTANT_BOUNDARY_MISMATCH", "CHAT_NONWHITESPACE_AFTER_TERMINATOR",
    "CHAT_TOKEN_PREFIX_BOUNDARY_MISMATCH", "CHAT_TOKEN_TERMINATOR_BOUNDARY_MISMATCH",
))


def initialize_worker(tokenizer_root, gpqa):
    """Every worker owns one tokenizer and exact matcher; never loads weights."""
    global _worker_matcher, _worker_tokenizer
    try:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoTokenizer
        _worker_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_root, local_files_only=True, trust_remote_code=False)
        _worker_matcher = core.GPQAMatcher(gpqa)
    except Exception:
        raise RuntimeError("WORKER_INITIALIZATION_FAILED") from None


def prepare_row(row, matcher, tokenizer):
    """Pure row work; defer token errors until main-process dedup retains row."""
    flags = core.field_failures(row)
    explicit = row["subject"] in core.SUBJECTS
    hits = matcher.matches(row) if explicit else {}
    reason = next((key for key, flag in flags.items() if flag), None)
    if reason is None:
        reason = next((key for key, flag in hits.items() if flag), None)
    result = {"row": row, "flags": flags, "hits": hits, "reason": reason,
              "tokens": None, "token_error": None}
    if reason is None:
        try:
            result["tokens"] = core.tokenize_record(tokenizer, row)
        except Exception as exc:
            # A duplicate's unused tokenization must not change the sequential
            # algorithm's behavior. No third-party exception text crosses IPC.
            result["token_error"] = (str(exc) if isinstance(exc, ValueError) and str(exc) in _token_error_codes
                                     else "WORKER_TOKENIZATION_FAILED")
    return result


def process_batch(rows):
    try:
        return [prepare_row(row, _worker_matcher, _worker_tokenizer) for row in rows]
    except Exception:
        raise RuntimeError("WORKER_ROW_PROCESSING_FAILED") from None


def ordered_parallel_batches(row_batches, workers, initializer, initargs, processor):
    """Bound queued input/results to workers batches, preserving source order."""
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 120:
        raise ValueError("INVALID_WORKER_COUNT")
    if workers == 1:
        initializer(*initargs)
        for rows in row_batches:
            yield processor(rows)
        return
    iterator = iter(row_batches)
    # spawn avoids inheriting an already-used tokenizer's native thread state.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initializer, initargs=initargs) as executor:
        pending = deque()
        for _ in range(workers):
            rows = next(iterator, None)
            if rows is None:
                break
            pending.append(executor.submit(processor, rows))
        while pending:
            future = pending.popleft()
            result = future.result()
            rows = next(iterator, None)
            if rows is not None:
                pending.append(executor.submit(processor, rows))
            yield result


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def event(stage, **counts):
    print(json.dumps({"stage": stage, **counts}, ensure_ascii=False), flush=True)


def load_config(path):
    config = json.loads(Path(path).read_text())
    if config["source_revision"] != "8df5586005374acba25aecc4f5469ce30fec605c":
        raise ValueError("SOURCE_REVISION_MISMATCH")
    if config["source_repo"] != "MegaScience/MegaScience":
        raise ValueError("SOURCE_REPO_MISMATCH")
    return config


def batches(config):
    import pyarrow.parquet as pq
    batch_size = config.get("worker_batch_size", 512)
    if not isinstance(batch_size, int) or not 1 <= batch_size <= 512:
        raise ValueError("INVALID_WORKER_BATCH_SIZE")
    yield from pq.ParquetFile(config["source_path"]).iter_batches(
        batch_size=batch_size, columns=["question", "answer", "subject", "reference_answer", "source"])


def inspect(config):
    import pyarrow.parquet as pq
    started = time.monotonic()
    source = pq.ParquetFile(config["source_path"])
    schema = {field.name: str(field.type) for field in source.schema_arrow}
    expected = {"question", "answer", "subject", "reference_answer", "source"}
    if set(schema) != expected or any(value not in ("string", "large_string") for value in schema.values()):
        write_json(Path(config["output_root"]) / "inspect.json", {"schema": schema, "status": "SCHEMA_DIFFERENCE"})
        raise ValueError("MATERIAL_SOURCE_SCHEMA_DIFFERENCE")
    subjects, sources, cross = Counter(), Counter(), Counter()
    fields, rows = Counter(), 0
    for batch in batches(config):
        for row in batch.to_pylist():
            rows += 1
            subjects[row["subject"]] += 1
            sources[row["source"]] += 1
            cross[(row["subject"], row["source"])] += 1
            fields.update({key: int(flag) for key, flag in core.field_failures(row).items()})
        if rows % 100352 == 0:
            event("inspect", scanned_rows=rows)
    result = {"schema": schema, "input_rows": rows, "row_groups": source.num_row_groups,
              "subjects": [{"subject": key, "rows": count} for key, count in subjects.items()],
              "sources": [{"source": key, "rows": count} for key, count in sources.items()],
              "subject_source": [{"subject": key[0], "source": key[1], "rows": count}
                                 for key, count in cross.items()],
              "independent_field_failures": dict(fields), "elapsed_seconds": time.monotonic() - started}
    differences = {}
    if rows != config["expected_rows"]:
        differences["input_rows"] = {"expected": config["expected_rows"], "actual": rows}
    for subject, count in config["expected_subject_counts"].items():
        if subjects[subject] != count:
            differences[subject] = {"expected": count, "actual": subjects[subject]}
    result["expected_count_differences"] = differences
    write_json(Path(config["output_root"]) / "inspect.json", result)
    event("inspect_complete", input_rows=rows, explicit_science_rows=sum(subjects[x] for x in core.SUBJECTS),
          material_differences=len(differences))
    if differences:
        raise ValueError("MATERIAL_SOURCE_COUNTS_DIFFERENCE")
    return result


def quantiles(values):
    import numpy as np
    if not values:
        return {"count": 0}
    return {"count": len(values), "sum": int(sum(values)),
            "quantiles": {str(p): float(np.quantile(values, p)) for p in (0, .25, .5, .75, .9, .95, .99, 1)}}


def build(config):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import transformers
    from transformers import AutoTokenizer
    started = time.monotonic()
    root = Path(config["output_root"])
    inspected = json.loads((root / "inspect.json").read_text())
    if inspected["expected_count_differences"]:
        raise ValueError("SOURCE_INSPECTION_NOT_ACCEPTED")
    gpqa, pool_summary = core.validate_gpqa_pool(json.loads(Path(config["gpqa_path"]).read_text()))
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_root"], local_files_only=True,
                                             trust_remote_code=False)
    # Remote-only synthetic template smoke before any real text is tokenized.
    smoke = core.tokenize_record(tokenizer, {"question": "Synthetic x + 1 = 2.",
            "answer": "Subtract one.", "reference_answer": "1"})
    write_json(root / "tokenizer_evidence.json", {"repo": config["tokenizer_repo"],
        "revision": config["tokenizer_revision"], "local_root": config["tokenizer_root"],
        "tokenizer_class": type(tokenizer).__name__, "transformers_version": transformers.__version__,
        "numpy_version": np.__version__, "pyarrow_version": pa.__version__,
        "chat_template": tokenizer.chat_template, "special_tokens_map": tokenizer.special_tokens_map,
        "eos_token": tokenizer.eos_token, "eos_token_id": tokenizer.eos_token_id,
        "synthetic_total_tokens": smoke["total_tokens"], "synthetic_supervised_tokens": smoke["supervised_tokens"],
        "thinking_argument_supplied": False, "truncation": False,
        "data_workers": config.get("workers", 1), "worker_batch_size": config.get("worker_batch_size", 512),
        "max_inflight_batches": config.get("workers", 1), "tokenizer_internal_parallelism": False})
    del tokenizer, smoke
    schema = pa.schema([("id", pa.string()), ("row_number", pa.int64()),
        ("subject", pa.string()), ("source", pa.string()), ("question", pa.string()),
        ("answer", pa.string()), ("reference_answer", pa.string()),
        ("input_ids", pa.list_(pa.int32())), ("labels", pa.list_(pa.int32())),
        ("attention_mask", pa.list_(pa.int8())), ("prompt_tokens", pa.int64()),
        ("supervised_end", pa.int64()), ("supervised_tokens", pa.int64()), ("total_tokens", pa.int64())])
    first, independent = Counter(), Counter()
    dedup = core.ExactDeduplicator()
    metadata, buffer = [], []
    input_rows = valid_qa = valid_qar = 0
    writer = pq.ParquetWriter(root / "eligible.parquet", schema, compression="zstd")
    with (root / "removed.jsonl").open("x") as removed:
        try:
            prepared = ordered_parallel_batches(
                (batch.to_pylist() for batch in batches(config)), config.get("workers", 1),
                initialize_worker, (config["tokenizer_root"], gpqa), process_batch)
            for batch in prepared:
                for result in batch:
                    row = result["row"]
                    row_number = input_rows
                    input_rows += 1
                    row.update(id=core.row_identity(config["source_revision"], row_number), row_number=row_number)
                    flags = result["flags"]
                    independent.update({key: int(flag) for key, flag in flags.items()})
                    explicit = row["subject"] in core.SUBJECTS
                    qa = explicit and core.nonempty_string(row["question"]) and core.nonempty_string(row["answer"])
                    valid_qa += int(qa)
                    valid_qar += int(qa and core.nonempty_string(row["reference_answer"]))
                    # Independent GPQA hit counts are measured on explicit science rows;
                    # field-invalid rows remain in the denominator and strings alone are compared.
                    hits = result["hits"]
                    independent.update({key: int(flag) for key, flag in hits.items()})
                    reason = result["reason"]
                    if reason is None and not dedup.add(row):
                        reason = "internal_duplicate"
                    if reason is not None:
                        first[reason] += 1
                        removed.write(json.dumps({"id": row["id"], "row_number": row_number, "reason": reason}) + "\n")
                        continue
                    if result["token_error"]:
                        raise ValueError(result["token_error"])
                    tokens = result["tokens"]
                    row.update(tokens)
                    buffer.append(row)
                    metadata.append({key: row[key] for key in ("id", "row_number", "subject", "source", "total_tokens", "supervised_tokens", "prompt_tokens")})
                    if len(buffer) >= 256:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                        buffer.clear()
                if input_rows % 50176 == 0:
                    event("build", scanned_rows=input_rows, eligible_rows=len(metadata))
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
        finally:
            writer.close()
    dedup_summary = dedup.summary()
    del dedup
    if input_rows != inspected["input_rows"] or input_rows != len(metadata) + sum(first.values()):
        raise ValueError("FILTER_COUNT_CONSERVATION_FAILED")
    views = {str(limit): [row for row in metadata if row["total_tokens"] <= limit] for limit in (4096, 8192, 16384)}
    eligible = views[str(config["max_length"])]
    train, dev, split = core.stratified_split(eligible, config["dev_size"])
    prefix, budget = core.budget_prefix(train, config["target_tokens"])
    for name, rows in (("eligible_ids", metadata), ("train_ids", train), ("dev_ids", dev),
                       ("prefix32m_ids", prefix), ("calibration128_ids", train[:128])):
        write_json(root / (name + ".json"), [row["id"] for row in rows])
    with (root / "eligible_metadata.jsonl").open("x") as stream:
        for row in metadata:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"input_rows": input_rows, "eligible_before_length": len(metadata),
        "eligible_within_length": len(eligible), "outside_length_view": len(metadata) - len(eligible),
        "first_failure": dict(first), "independent_hits": dict(independent),
        "independent_gpqa_scope": "all explicit science rows, string fields only",
        "explicit_science_valid_question_answer": valid_qa,
        "explicit_science_valid_question_answer_reference": valid_qar,
        "reference_requirement_loss": valid_qa - valid_qar,
        "dedup": dedup_summary, "gpqa_input": pool_summary,
        "split": split, "budget": budget,
        "length_curves": {limit: {"samples": len(rows), "total_tokens": sum(r["total_tokens"] for r in rows),
                          "supervised_tokens": sum(r["supervised_tokens"] for r in rows)} for limit, rows in views.items()},
        "token_stats": {name: quantiles([row[name] for row in metadata])
                        for name in ("total_tokens", "supervised_tokens", "prompt_tokens")},
        "train_tokens": {name: sum(row[name] for row in train) for name in ("total_tokens", "supervised_tokens")},
        "dev_tokens": {name: sum(row[name] for row in dev) for name in ("total_tokens", "supervised_tokens")},
        "elapsed_seconds": time.monotonic() - started, "all_candidates_preserved": True,
        "length_limit_and_32m_prefix_are_planning_views": True,
        "limitations": ["Main448 mechanical exact/complete-question substring checks only",
            "No semantic, paraphrase, translation, difficulty or answer-correctness review",
            "No textbook/family identities available; exact-question split isolation only"]}
    write_json(root / "summary.json", summary)
    event("build_complete", input_rows=input_rows, eligible_before_length=len(metadata),
          eligible_within_length=len(eligible), train=len(train), dev=len(dev), prefix_samples=len(prefix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "build", "verify"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary-only", action="store_true", required=True)
    parser.add_argument("--from-persisted-output", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "verify":
        if not args.from_persisted_output:
            raise ValueError("PERSISTED_READBACK_FLAG_REQUIRED")
        os.execv(sys.executable, [sys.executable, str(Path(__file__).with_name("phase14_data_verify.py")),
            "--config", args.config, "--summary-only", "--from-persisted-output"])
    {"inspect": inspect, "build": build}[args.command](config)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never propagate row text, tokenizer text or exception traceback into logs.
        code = str(exc) if isinstance(exc, ValueError) and str(exc).isupper() and " " not in str(exc) else type(exc).__name__
        event("failure", error_type=type(exc).__name__, error_code=code)
        sys.exit(1)
