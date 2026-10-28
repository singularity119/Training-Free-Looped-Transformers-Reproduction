#!/usr/bin/env python3
"""Recover and seal the declared five-benchmark matrix without opening scoring data."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sqlite3
import tempfile

from tflt.loopscope.phase12_followup_acquisition import load_inputs, schedule, key, validate_raw, require
from tflt.loopscope.phase12_followup_scoring import extract_one, validate_schedule, SCHEMA


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def records(roots):
    for root in roots:
        require((Path(root) / "experiment.json").is_file(), "attempt configuration missing: " + str(root))
        # persist_record closes these before the aggregate stream is written.
        # A terminal interrupt may leave that stream open or its last line partial.
        paths = sorted((Path(root) / "runs").glob("worker-*/records/record-*.jsonl"))
        for path in paths:
            with path.open(encoding="utf-8") as stream:
                count = 0
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        try:
                            count += 1
                            require(count == 1, "closed record object contains multiple records: " + str(path))
                            yield json.loads(line)
                        except json.JSONDecodeError as error:
                            raise ValueError(f"unclosed raw line {path}:{line_number}") from error
                require(count == 1, "closed record object is empty: " + str(path))


def collect(connection, roots, expected):
    lookup = {key(item): item for item in expected}
    count = 0
    for raw in records(roots):
        identity = key(raw)
        require(identity in lookup, "raw record outside the declared schedule")
        if raw.get("status") != "OK":
            continue
        validate_raw(raw, lookup[identity])
        try:
            connection.execute("INSERT INTO raw VALUES (?, ?)",
                               (json.dumps(identity), json.dumps(raw, ensure_ascii=False, allow_nan=False)))
        except sqlite3.IntegrityError as error:
            raise ValueError("duplicate complete raw across attempts: " + str(identity)) from error
        count += 1
        if count % 1000 == 0:
            connection.commit()
    connection.commit()
    return count


def run(action, inference_dir, root, source_commit):
    root = Path(root)
    config = json.loads((root / "experiment.json").read_text())
    require(config["source_commit"] == source_commit and config["phase"] == "formal"
            and config["planned_records"] == 160370, "formal source or denominator differs")
    rows = load_inputs(inference_dir)
    expected = schedule(rows)
    validate_schedule(rows, expected, False)
    prior = config.get("prior_roots", [])
    require(len(prior) == len(set(prior)) and str(root) not in prior, "attempt roots overlap")
    with tempfile.TemporaryDirectory(prefix="p12-followup-seal-") as temporary:
        connection = sqlite3.connect(str(Path(temporary) / "raw.sqlite"))
        connection.execute("CREATE TABLE raw (identity TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        acquired = collect(connection, prior + ([root] if action == "close" else []), expected) if prior or action == "close" else 0
        if action == "prepare":
            missing = [item for item in expected if connection.execute(
                "SELECT 1 FROM raw WHERE identity=?", (json.dumps(key(item)),)).fetchone() is None]
            write_json(root / "schedule.json", expected)
            write_json(root / "selection.json", missing)
            receipt = {"status": "MISSING_ONLY_SCHEDULE_READY", "planned": len(expected),
                       "prior_successful": acquired, "missing": len(missing), "prior_roots": prior,
                       "source_commit": source_commit, "target_gold_loaded": False}
            write_json(root / "recovery_ready.json", receipt)
            return receipt
        require(acquired == len(expected), f"raw acquisition incomplete: {len(expected)-acquired} missing")
        output = root / "sealed"
        output.mkdir(exist_ok=False)
        lookup = {row["identity"]: row for row in rows}
        counts, eos, tokens, parser = Counter(), Counter(), 0, Counter()
        with (output / "raw_and_extractions.jsonl").open("x", encoding="utf-8") as stream:
            for index, planned in enumerate(expected):
                raw = json.loads(connection.execute("SELECT payload FROM raw WHERE identity=?",
                                                   (json.dumps(key(planned)),)).fetchone()[0])
                decision = extract_one(lookup[planned["identity"]], raw["raw_completion"])
                sealed = {**planned, "raw_record": raw, "extraction": decision, "target_gold_loaded": False}
                stream.write(json.dumps(sealed, ensure_ascii=False, allow_nan=False) + "\n")
                counts[(planned["benchmark"], planned["cell_key"])] += 1
                eos[str(raw["eos_reached"])] += 1
                tokens += raw["generated_token_count"]
                parser[decision.get("extraction_status", "unknown")] += 1
                if (index + 1) % 1000 == 0:
                    print(json.dumps({"event": "BLIND_EXTRACTION_PROGRESS", "completed": index+1,
                                      "planned": len(expected), "target_gold_loaded": False}), flush=True)
        seal = {"schema": SCHEMA, "scope": "FORMAL_TEST", "planned_records": expected,
                "records_file": "raw_and_extractions.jsonl", "expected_n": len(expected),
                "raw_received_n": acquired, "engineering_missing_n": 0,
                "all_planned_identities_recorded": True, "acquisition_complete": True,
                "both_supergpqa_decisions_sealed": True, "target_gold_loaded": False,
                "parser_runtime": {"python": platform.python_version(), "platform": platform.system()},
                "source_commit": source_commit, "prior_roots": prior}
        write_json(output / "blind_seal.json", seal)
        # Independently reread the just-closed object without keeping raw/token arrays in memory.
        closed = 0
        with (output / "raw_and_extractions.jsonl").open() as stream:
            for planned, line in zip(expected, stream, strict=True):
                item = json.loads(line)
                require(key(item) == key(planned) and item["target_gold_loaded"] is False,
                        "closed blind record identity/barrier mismatch")
                validate_raw(item["raw_record"], planned)
                closed += 1
        require(closed == len(expected), "closed object record count differs")
        result = {"status": "RAW_AND_BLIND_EXTRACTION_SEALED", "records": closed,
                  "source_commit": source_commit, "target_gold_loaded": False,
                  "blind_seal": str(output / "blind_seal.json"), "generated_tokens": tokens,
                  "eos_counts": dict(eos), "extraction_statuses": dict(parser),
                  "cell_counts": [{"benchmark": b, "cell_key": c, "n": n} for (b, c), n in counts.items()]}
        write_json(root / "formal_complete.json", result)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "close"))
    p.add_argument("--inference-dir", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source-commit", required=True)
    a = p.parse_args()
    print(json.dumps(run(a.action, a.inference_dir, a.root, a.source_commit)), flush=True)
