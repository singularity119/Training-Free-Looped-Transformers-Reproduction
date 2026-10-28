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
from tflt.loopscope.phase12_followup_population import schedule_for_plan, validate_expected

SUBSET_SCHEMA = "loopscope.phase12.followup.subset.scoring.v1"


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def records(roots, *, with_source=False):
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
                            raw = json.loads(line)
                            yield (raw, str(path)) if with_source else raw
                        except json.JSONDecodeError as error:
                            raise ValueError(f"unclosed raw line {path}:{line_number}") from error
                require(count == 1, "closed record object is empty: " + str(path))


def closed_object_paths(roots):
    """Small stop-stability observation; closed immutable payloads need one read."""
    return sorted(str(path) for root in roots
                  for path in (Path(root) / "runs").glob("worker-*/records/record-*.jsonl"))


def collect(connection, roots, expected, *, universe_expected=None, extras=None, statistics=None):
    """Validate every complete old raw, storing only the requested main matrix.

    ``extras`` is an optional callable or list receiving a small source index;
    the original complete raw is neither copied, deleted nor rescored here.
    """
    lookup = {key(item): item for item in expected}
    require(len(lookup) == len(expected), "duplicate declared response")
    universe = expected if universe_expected is None else universe_expected
    universe_lookup = {key(item): item for item in universe}
    require(len(universe_lookup) == len(universe) and set(lookup) <= set(universe_lookup),
            "main matrix is not a disjoint subset of the original response universe")
    connection.execute("CREATE TABLE IF NOT EXISTS seen_success (identity TEXT PRIMARY KEY)")
    stats = statistics if statistics is not None else {}
    stats.update(total_valid_n=0, retained_extra_n=0, valid_n_by_root={}, selected_n_by_root={})
    count = 0
    for raw, source_path in records(roots, with_source=True):
        identity = key(raw)
        require(identity in universe_lookup, "raw record outside the original declared schedule")
        if raw.get("status") != "OK":
            continue
        validate_raw(raw, universe_lookup[identity])
        identity_json = json.dumps(identity)
        try:
            connection.execute("INSERT INTO seen_success VALUES (?)", (identity_json,))
        except sqlite3.IntegrityError as error:
            raise ValueError("duplicate complete raw across attempts: " + str(identity)) from error
        source_root = str(Path(source_path).parents[3])
        stats["total_valid_n"] += 1
        stats["valid_n_by_root"][source_root] = stats["valid_n_by_root"].get(source_root, 0) + 1
        if identity in lookup:
            # Old and reduced plans deliberately share the exact original key,
            # seed and recipe; reject a reindexed continuation before reuse.
            require(lookup[identity] == universe_lookup[identity], "reduced response changed its original recipe or seed")
            connection.execute("INSERT INTO raw VALUES (?, ?)",
                               (identity_json, json.dumps(raw, ensure_ascii=False, allow_nan=False)))
            count += 1
            stats["selected_n_by_root"][source_root] = stats["selected_n_by_root"].get(source_root, 0) + 1
        else:
            stats["retained_extra_n"] += 1
            index = {**universe_lookup[identity], "status": "VALID_COMPLETE_ARCHIVE_EXTRA",
                     "source_root": source_root, "source_path": source_path,
                     "generated_token_count": raw["generated_token_count"],
                     "raw_retained_in_place": True, "included_in_main_matrix": False,
                     "target_gold_loaded": False}
            if extras is not None:
                extras(index) if callable(extras) else extras.append(index)
        if stats["total_valid_n"] % 1000 == 0:
            connection.commit()
    connection.commit()
    return count


def run(action, inference_dir, root, source_commit):
    require(action in ("prepare", "close"), "unknown recovery/sealing action")
    root = Path(root)
    config = json.loads((root / "experiment.json").read_text())
    require(config["source_commit"] == source_commit and config["phase"] == "formal",
            "formal source differs")
    rows = load_inputs(inference_dir)
    population_plan = config.get("population_plan")
    universe = schedule(rows)
    if population_plan is None:
        require(config["planned_records"] == 160370, "formal denominator differs")
        expected = universe
        validate_schedule(rows, expected, False)
    else:
        expected = schedule_for_plan(rows, population_plan)
        validate_expected(rows, expected, population_plan)
        require(config["planned_records"] == len(expected) == population_plan["expected_n"],
                "reduced formal denominator differs")
    prior = config.get("prior_roots", [])
    require(len(prior) == len(set(prior)) and str(root) not in prior, "attempt roots overlap")
    prior_paths_before = closed_object_paths(prior) if action == "prepare" else None
    with tempfile.TemporaryDirectory(prefix="p12-followup-seal-") as temporary:
        connection = sqlite3.connect(str(Path(temporary) / "raw.sqlite"))
        connection.execute("CREATE TABLE raw (identity TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        stats = {}
        index_path = root / ("retained_extras_index.jsonl" if action == "prepare" else "retained_extras_closed_index.jsonl")
        with index_path.open("x", encoding="utf-8") as archive_index:
            def retain_extra(item):
                archive_index.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            acquired = collect(connection, prior + ([root] if action == "close" else []), expected,
                universe_expected=universe, extras=retain_extra, statistics=stats)
        total_prior_valid = sum(stats["valid_n_by_root"].get(str(Path(path)), 0) for path in prior)
        retained = {"retained_extra_n": stats["retained_extra_n"],
                    "total_prior_valid_n": total_prior_valid,
                    "retained_extras_index": str(index_path),
                    "all_prior_closed_raw_validated": True,
                    "extras_policy": "Preserved at original source paths, not rerun, not included in the reduced main score"}
        if action == "prepare":
            require(closed_object_paths(prior) == prior_paths_before,
                    "prior closed-raw object paths changed during recovery; wait for stopped jobs and use a fresh root")
            missing = [item for item in expected if connection.execute(
                "SELECT 1 FROM raw WHERE identity=?", (json.dumps(key(item)),)).fetchone() is None]
            write_json(root / "schedule.json", expected)
            write_json(root / "selection.json", missing)
            receipt = {"status": "MISSING_ONLY_SCHEDULE_READY", "planned": len(expected),
                       "prior_successful": acquired, "missing": len(missing), "prior_roots": prior,
                       "source_commit": source_commit, "target_gold_loaded": False}
            receipt.update(retained)
            receipt.update(prior_closed_object_paths_n=len(prior_paths_before),
                           prior_closed_object_rescan_stable=True)
            if population_plan is not None:
                receipt["population_plan"] = population_plan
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
        seal = {"schema": SCHEMA if population_plan is None else SUBSET_SCHEMA,
                "scope": "FORMAL_TEST", "planned_records": expected,
                "records_file": "raw_and_extractions.jsonl", "expected_n": len(expected),
                "raw_received_n": acquired, "engineering_missing_n": 0,
                "all_planned_identities_recorded": True, "acquisition_complete": True,
                "both_supergpqa_decisions_sealed": True, "target_gold_loaded": False,
                "parser_runtime": {"python": platform.python_version(), "platform": platform.system()},
                "source_commit": source_commit, "prior_roots": prior, **retained}
        if population_plan is not None:
            seal.update(population_plan=population_plan,
                scientific_scope="USER_REDUCED_EXPLORATORY_SUBSAMPLE",
                aime_rollouts_per_question=8, aime_records_per_cell=240,
                aime_metric="Mean accuracy=correct_count/240 per cell; not pass@8 or majority vote",
                report_alignment="User-reduced8 responses, not the report-aligned64 protocol",
                parser_rule_scope="Unchanged owned B blind extract_one rules; new population, separate seal schema")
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
        result.update(retained)
        if population_plan is not None:
            result.update(population_plan=population_plan, blind_seal_schema=SUBSET_SCHEMA,
                          scientific_scope="USER_REDUCED_EXPLORATORY_SUBSAMPLE")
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
