"""Assemble and directly verify the five followup preparation packages on CPU.

No model, scoring execution, or access to the active Phase12 experiment is used.
The source adapters own native splits and order; this module never filters rows.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import unicodedata

SUITES = ("autologi", "aime2025", "zebralogic", "livecodebench", "supergpqa")
REQUIRED_INPUT = {"identity", "benchmark", "task", "source_id", "source_index",
                  "split", "language", "user_message", "problem", "answer_spec"}
FORBIDDEN_INPUT = {"answer", "target", "gold", "solution", "solutions", "private_test_cases",
                   "private_tests", "verification_code", "verifier", "test_code"}


def read_rows(path):
    # Only physical LF lines delimit JSONL; native problem strings can contain U+2028.
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_pair(inputs, scoring):
    require(bool(inputs), "empty suite")
    identities = [row["identity"] for row in inputs]
    require(len(set(identities)) == len(identities), "input identity collision")
    require(identities == [row["identity"] for row in scoring], "scoring membership/order differs")
    for row in inputs:
        require(REQUIRED_INPUT <= row.keys(), "missing required input fields")
        require(not (FORBIDDEN_INPUT & row.keys()), "scoring field in inference record")
        require(isinstance(row["user_message"], str) and row["user_message"].strip(), "empty prompt")
        require(isinstance(row["problem"], str) and row["problem"].strip(), "empty source problem")
    return identities


def duplicate_questions(rows):
    exact, normalized = defaultdict(list), defaultdict(list)
    for row in rows:
        question = row["problem"]
        exact[question].append(row["identity"])
        normalized[" ".join(unicodedata.normalize("NFKC", question).split())].append(row["identity"])
    return {"exact": [v for v in exact.values() if len(v) > 1],
            "nfkc_whitespace": [v for v in normalized.values() if len(v) > 1]}


def assemble(source_root, output_root):
    source_root, output_root = Path(source_root), Path(output_root)
    require(not output_root.exists(), "assembly requires a fresh output directory")
    loaded = {}
    for suite in SUITES:
        inputs = read_rows(source_root / suite / "inference.jsonl")
        scoring = read_rows(source_root / suite / "scoring.jsonl")
        validate_pair(inputs, scoring)
        loaded[suite] = inputs
    all_ids = [row["identity"] for rows in loaded.values() for row in rows]
    require(len(set(all_ids)) == len(all_ids), "cross-suite identity collision")
    (output_root / "inference").mkdir(parents=True)
    (output_root / "scoring").mkdir()
    metadata = {"schema": "loopscope.phase12.followup.preparation.v1", "status": "PREPARATION_ONLY",
                "model_or_sampling_authorized": False, "membership_file": "membership.jsonl", "suites": []}
    audit = {"suite_checks": {}}
    membership = []
    for suite, rows in loaded.items():
        for source_name, dest_scope, dest_name in [
            ("inference.jsonl", "inference", suite + ".jsonl"),
            ("scoring.jsonl", "scoring", suite + "_scoring.jsonl"),
            ("examples.jsonl", "inference", suite + "_examples.jsonl"),
        ]:
            shutil.copyfile(source_root / suite / source_name, output_root / dest_scope / dest_name)
        assets = source_root / suite / "scorer_assets"
        if assets.exists():
            shutil.copytree(assets, output_root / "scoring" / (suite + "_assets"))
        metadata["suites"].append({"suite": suite, "benchmark": rows[0]["benchmark"], "n": len(rows),
                                  "input_file": suite + ".jsonl", "examples_file": suite + "_examples.jsonl",
                                  "task_counts": dict(Counter(row["task"] for row in rows)),
                                  "source_metadata": "source_metadata/" + suite + ".json"})
        audit["suite_checks"][suite] = {"n": len(rows), "identity_unique": True,
                                        "scoring_membership": "complete_and_ordered",
                                        "duplicates": duplicate_questions(rows),
                                        "source_adapter_audit": str(source_root / suite / "audit.json")}
        membership.extend({key: row[key] for key in ("identity", "benchmark", "task", "source_id", "source_index")}
                          for row in rows)
    (output_root / "inference/membership.jsonl").write_text("".join(json.dumps(row) + "\n" for row in membership))
    metadata_dir = output_root / "inference/source_metadata"
    metadata_dir.mkdir()
    for suite in SUITES:
        # Parent executor reviews these fixed provenance documents before publish.
        shutil.copyfile(source_root / suite / "source_metadata.json", metadata_dir / (suite + ".json"))
    auxiliary = source_root / "zebralogic/auxiliary_mc"
    if auxiliary.exists():
        aux_inputs = read_rows(auxiliary / "inference.jsonl")
        aux_scoring = read_rows(auxiliary / "scoring.jsonl")
        aux_ids = validate_pair(aux_inputs, aux_scoring)
        require(not (set(aux_ids) & set(all_ids)), "auxiliary identity namespace overlaps primary")
        dest = output_root / "auxiliary/zebralogic_mc"
        (dest / "inference").mkdir(parents=True)
        (dest / "scoring").mkdir()
        for source_name, dest_name in [("inference.jsonl", "inference/inputs.jsonl"),
                                       ("scoring.jsonl", "scoring/targets.jsonl"),
                                       ("source_metadata.json", "inference/source_metadata.json"),
                                       ("examples.jsonl", "inference/examples.jsonl")]:
            shutil.copyfile(auxiliary / source_name, dest / dest_name)
        metadata["auxiliary"] = [{"suite": "zebralogic_mc", "n": len(aux_inputs),
                                   "prefix": "auxiliary/zebralogic_mc/", "part_of_primary": False}]
        (dest / "inference/membership.jsonl").write_text("".join(
            json.dumps({key: row[key] for key in ("identity", "benchmark", "task", "source_id", "source_index")}) + "\n"
            for row in aux_inputs))
    (output_root / "inference/metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    (output_root / "assembly_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return metadata, audit


def verify_package(root, reference=None):
    root = Path(root)
    metadata = json.loads((root / "inference/metadata.json").read_text())
    require(tuple(item["suite"] for item in metadata["suites"]) == SUITES, "suite membership differs")
    counts = {}
    actual_membership = []
    for item in metadata["suites"]:
        suite = item["suite"]
        inputs = read_rows(root / "inference" / item["input_file"])
        scoring = read_rows(root / "scoring" / (suite + "_scoring.jsonl"))
        validate_pair(inputs, scoring)
        require(len(inputs) == item["n"], "suite count differs")
        require(dict(Counter(row["task"] for row in inputs)) == item["task_counts"], "task counts differ")
        counts[suite] = len(inputs)
        actual_membership.extend({key: row[key] for key in ("identity", "benchmark", "task", "source_id", "source_index")}
                                 for row in inputs)
    require(read_rows(root / "inference" / metadata["membership_file"]) == actual_membership,
            "full membership manifest differs")
    auxiliary_counts = {}
    for item in metadata.get("auxiliary", []):
        folder = root / item["prefix"]
        inputs, targets = read_rows(folder / "inference/inputs.jsonl"), read_rows(folder / "scoring/targets.jsonl")
        validate_pair(inputs, targets)
        require(read_rows(folder / "inference/membership.jsonl") == [
            {key: row[key] for key in ("identity", "benchmark", "task", "source_id", "source_index")}
            for row in inputs], "auxiliary manifest differs")
        require(len(inputs) == item["n"] and item["part_of_primary"] is False, "auxiliary membership differs")
        auxiliary_counts[item["suite"]] = len(inputs)
    compared = []
    if reference:
        for scope in ("inference", "scoring") + (("auxiliary",) if metadata.get("auxiliary") else ()):
            original = Path(reference) / scope
            names = sorted(p.relative_to(original).as_posix() for p in original.rglob("*") if p.is_file())
            actual = sorted(p.relative_to(root / scope).as_posix() for p in (root / scope).rglob("*") if p.is_file())
            require(names == actual, "published file membership differs")
            for name in names:
                # Streaming direct comparison keeps large private-test assets bounded.
                with (original / name).open("rb") as left, (root / scope / name).open("rb") as right:
                    while True:
                        a, b = left.read(1024 * 1024), right.read(1024 * 1024)
                        require(a == b, "direct content reread differs: " + name)
                        if not a:
                            break
                compared.append(scope + "/" + name)
    return {"status": "COMPLETE", "counts": counts, "total": sum(counts.values()), "auxiliary_counts": auxiliary_counts,
            "direct_compared_files": compared, "formal_inference_performed": False}
