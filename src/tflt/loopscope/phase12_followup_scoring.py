"""Five new benchmark scoring: explicit schedule, blind seal, separate gold join."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import sys

BENCHMARKS = ("autologi", "aime2025", "zebralogic", "livecodebench", "supergpqa")
COUNTS = dict(zip(BENCHMARKS, (2458, 30, 1000, 167, 26529)))
SCHEMA = "loopscope.phase12.followup.scoring.v1"


def benchmark_name(row):
    return "livecodebench" if row["benchmark"] == "livecodebench_v5" else row["benchmark"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_inputs(inference_root, overlay_root=None):
    root = Path(inference_root)
    rows = []
    for benchmark in BENCHMARKS:
        path = (Path(overlay_root) / "inference/supergpqa_5shot_cot.jsonl"
                if benchmark == "supergpqa" and overlay_root else root / (benchmark + ".jsonl"))
        rows.extend(jsonl(path))
    validate_inputs(rows)
    return rows


def validate_inputs(rows):
    forbidden = {"answer", "answer_letter", "canonical_answer", "gold", "solution", "target",
                 "verifier", "private_test_cases", "public_test_cases", "score", "correct"}
    identities = [row["identity"] for row in rows]
    require(len(identities) == len(set(identities)), "input identity collision")
    for row in rows:
        require(not forbidden.intersection(row), "scoring fields in inference view")
        require(benchmark_name(row) in BENCHMARKS, "unknown benchmark")
    return rows


def key(row):
    require(all(isinstance(row.get(name), str) and row[name] for name in ("identity", "cell_id", "rollout_id")),
            "identity/cell_id/rollout_id must be explicit nonempty strings")
    return row["identity"], row["cell_id"], row["rollout_id"]


def validate_schedule(inputs, expected, synthetic):
    lookup = {row["identity"]: row for row in inputs}
    keys = [key(row) for row in expected]
    require(keys and len(keys) == len(set(keys)), "empty or duplicate planned response identity")
    aime = defaultdict(list)
    populations = defaultdict(set)
    scheduled_populations = defaultdict(set)
    for row in inputs:
        populations[benchmark_name(row)].add(row["identity"])
    for row in expected:
        require(row["identity"] in lookup, "planned identity outside inference inputs")
        scheduled_populations[(benchmark_name(lookup[row["identity"]]), row["cell_id"])].add(row["identity"])
        if lookup[row["identity"]]["benchmark"] == "aime2025" and not synthetic:
            index = row.get("rollout_index")
            require(type(index) is int and 0 <= index < 64 and
                    row["rollout_id"] == f"{row['identity']}/rollout-{index:03d}", "AIME rollout contract differs")
            aime[row["cell_id"]].append((row["identity"], index))
    if not synthetic:
        for (benchmark, _), identities in scheduled_populations.items():
            require(identities == populations[benchmark], "formal planned benchmark population is incomplete")
        population = {row["identity"] for row in inputs if row["benchmark"] == "aime2025"}
        for pairs in aime.values():
            require(len(population) == 30 and len(pairs) == 1920 and
                    set(pairs) == {(identity, index) for identity in population for index in range(64)},
                    "AIME requires full30*64 planned denominator per future cell")
    return lookup


def extract_one(row, raw):
    benchmark = benchmark_name(row)
    if benchmark in ("autologi", "zebralogic"):
        from .phase12_followup_scoring_knowledge import _bounded
        return _bounded(benchmark, row, raw, 5, worker=_logic_extract_worker)
    if benchmark in ("aime2025", "supergpqa"):
        from .phase12_followup_scoring_knowledge import extract
        return extract(benchmark, row, raw)
    from .phase12_followup_scoring_lcb import extract
    result = extract(row, raw)
    return dict(result, extraction_status=result["status"])


def _logic_extract_worker(connection, benchmark, row, raw):
    """Only our literal/JSON parser runs here; never a candidate or verifier."""
    from .phase12_parser_resources import snapshot, failure
    before = snapshot()
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        from .phase12_followup_scoring_logic import extract
        connection.send(extract(benchmark, row, raw))
    except Exception as error:
        connection.send({"extraction_status": "PARSER_ERROR", "exception_type": type(error).__name__,
                         "parser_diagnostics": failure(before)})
    finally:
        connection.close()


def blind_seal(inputs, expected, raw_records, output_dir, *, synthetic=False):
    """No scoring data is accepted here; both Super decisions are sealed together."""
    validate_inputs(inputs)
    if synthetic:
        require(all(row.get("engineering_synthetic") is True for row in inputs), "synthetic flag needs artificial inputs")
    lookup = validate_schedule(inputs, expected, synthetic)
    wanted = {key(row) for row in expected}
    raw_by_key = {}
    for row in raw_records:
        identity = key(row)
        require(identity in wanted and identity not in raw_by_key, "unexpected or duplicate raw response")
        require(not {"gold", "target", "answer", "correct", "score", "extraction"}.intersection(row),
                "raw producer must not carry scoring decisions or gold")
        require(isinstance(row.get("raw_completion"), (str, type(None))), "raw completion must be text or explicit missing")
        raw_by_key[identity] = row
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    missing = 0
    with (output / "raw_and_extractions.jsonl").open("x") as handle:
        for planned in expected:
            raw = raw_by_key.get(key(planned))
            source = lookup[planned["identity"]]
            if raw is None or raw.get("raw_completion") is None:
                missing += 1
                decision = {"extraction_status": "engineering_missing", "value": None}
            else:
                decision = extract_one(source, raw["raw_completion"])
            record = {**planned, "benchmark": benchmark_name(source), "raw_record": raw,
                      "extraction": decision, "target_gold_loaded": False}
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    manifest = {"schema": SCHEMA, "scope": "SYNTHETIC" if synthetic else "FORMAL_TEST",
                "planned_records": expected, "records_file": "raw_and_extractions.jsonl",
                "expected_n": len(expected), "raw_received_n": len(raw_by_key), "engineering_missing_n": missing,
                "all_planned_identities_recorded": True, "acquisition_complete": missing == 0,
                "both_supergpqa_decisions_sealed": True, "target_gold_loaded": False}
    manifest["parser_runtime"] = {"python": platform.python_version(), "platform": sys.platform}
    write_json(output / "blind_seal.json", manifest)
    return manifest


def score_one(row, decision, target, sandbox):
    benchmark = benchmark_name(row)
    if decision.get("extraction_status") == "engineering_missing":
        return {"score_status": "engineering_missing", "correct": None, "execution_complete": False}
    if decision.get("extraction_status") == "PARSER_ERROR":
        return {"score_status": "parser_engineering_error", "correct": None, "execution_complete": False}
    if benchmark in ("aime2025", "supergpqa"):
        from .phase12_followup_scoring_knowledge import score
        return score(benchmark, decision, target, row)
    if benchmark == "zebralogic":
        from .phase12_followup_scoring_logic import score_zebra
        return score_zebra(decision, target.get("target", target), row)
    if benchmark == "autologi":
        if decision.get("extraction_status") != "ok":
            return {"score_status": "format_failure", "correct": False, "execution_complete": True}
        from .phase12_followup_scoring_logic import autologi_request
        return sandbox.autologi(autologi_request(decision, target))
    if decision.get("status") == "empty_code":
        return {"score_status": "format_failure", "correct": False, "execution_complete": True,
                "candidate_executed": False}
    from .phase12_followup_scoring_lcb import prepare_request
    return sandbox.livecodebench(prepare_request(decision, target))


def score_seal(inputs, scoring_root, manifest_path, output_dir, sandbox, *, synthetic_targets=None):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("schema") == SCHEMA and manifest.get("target_gold_loaded") is False and
            manifest.get("all_planned_identities_recorded") is True, "invalid blind seal")
    synthetic = manifest["scope"] == "SYNTHETIC"
    require(synthetic or manifest.get("acquisition_complete") is True,
            "formal acquisition missing work; gold remains sealed")
    require(synthetic == (synthetic_targets is not None), "synthetic target opt-in must match seal scope")
    lookup = validate_schedule(inputs, manifest["planned_records"], synthetic)
    records = list(jsonl(manifest_path.parent / manifest["records_file"]))
    require(len(records) == manifest["expected_n"] and
            {key(row) for row in records} == {key(row) for row in manifest["planned_records"]}, "sealed membership differs")
    needed = {row["identity"] for row in records}
    targets = {}
    if synthetic:
        require(all(row.get("engineering_synthetic") is True for row in inputs), "synthetic scoring needs artificial inputs")
        candidates = iter(synthetic_targets)
        for target in candidates:
            require(target["identity"] not in targets, "duplicate target")
            targets[target["identity"]] = target
    else:
        for benchmark in {row["benchmark"] for row in records}:
            for target in jsonl(Path(scoring_root) / (benchmark + "_scoring.jsonl")):
                if target["identity"] in needed:
                    require(target["identity"] not in targets, "duplicate scoring identity")
                    targets[target["identity"]] = target
    require(set(targets) == needed, "scoring identity membership differs")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    with (output / "scored.jsonl").open("x") as handle:
        for record in records:
            row = lookup[record["identity"]]
            result = score_one(row, record["extraction"], targets[record["identity"]], sandbox)
            handle.write(json.dumps({**record, "score": result, "target_gold_loaded": True,
                                     "extraction_was_blind": True}, ensure_ascii=False, allow_nan=False) + "\n")
            groups[(benchmark_name(row), record["cell_id"])].append((record, result))
    summary = []
    for (benchmark, cell), values in groups.items():
        n = len(values)
        valid = sum(type(value.get("correct")) is bool for _, value in values)
        correct = sum(value.get("correct") is True for _, value in values)
        item = {"benchmark": benchmark, "cell_id": cell, "planned_n": n, "scored_n": valid,
                "correct_n": correct, "environment_or_missing_n": n - valid, "complete": valid == n,
                "accuracy_percent": 100 * correct / n if valid == n else None,
                "score_statuses": dict(Counter(value.get("score_status", value.get("status", "unknown")) for _, value in values))}
        item["extraction_statuses"] = dict(Counter(record["extraction"].get("extraction_status", "unknown")
                                                 for record, _ in values))
        if benchmark == "aime2025":
            item.update(metric="mean_accuracy_over64_per_question" if not synthetic else "synthetic_integer_EM",
                        required_formal_denominator_per_cell=1920, pass_at_k_or_vote=False)
        if benchmark == "zebralogic":
            total = sum(value["total_cells"] for _, value in values if "total_cells" in value)
            right = sum(value["correct_cells"] for _, value in values if "correct_cells" in value)
            item.update(primary="full_grid_accuracy", cell_correct_n=right, cell_total_n=total,
                        auxiliary_cell_accuracy=right / total if total else None)
        if benchmark == "supergpqa":
            control_values = [value.get("author_control_correct") for _, value in values]
            control_valid = sum(type(value) is bool for value in control_values)
            control_correct = sum(value is True for value in control_values)
            item.update(author_control_correct_n=control_correct, author_control_scored_n=control_valid,
                        author_control_accuracy_percent=100 * control_correct / n if control_valid == n else None,
                        extraction_differences=dict(Counter(record["extraction"].get("divergence_reason") or "same"
                                                          for record, _ in values)))
            item["complete"] = item["complete"] and control_valid == n
        summary.append(item)
    result = {"schema": SCHEMA, "scope": manifest["scope"], "source_seal": str(manifest_path),
              "groups": summary, "complete": all(row["complete"] for row in summary),
              "benchmark_pooling": False, "formal_predictions_created": False, "target_gold_loaded": True,
              "scoring_runtime": {"python": platform.python_version(), "platform": sys.platform}}
    write_json(output / "summary.json", result)
    return result


def inspect_package(package_root, overlay_root):
    """Complete schema/identity/domain check, not solving or private unpickling."""
    root = Path(package_root)
    rows = load_inputs(root / "inference", overlay_root)
    by_benchmark = {benchmark: [row for row in rows if benchmark_name(row) == benchmark] for benchmark in BENCHMARKS}
    require({benchmark: len(value) for benchmark, value in by_benchmark.items()} == COUNTS, "prepared population differs")
    results = {}
    for benchmark in BENCHMARKS:
        inputs = by_benchmark[benchmark]
        n, public_n, private_bytes = 0, 0, 0
        modes = Counter()
        for source, target in zip(inputs, jsonl(root / "scoring" / (benchmark + "_scoring.jsonl"))):
            require(source["identity"] == target["identity"], "input/scoring order differs")
            if benchmark == "autologi":
                require(all(isinstance(target["verifier"].get(name), str) and target["verifier"][name]
                            for name in ("Inputs_Check_code", "Constraint_List_code", "Traverse_code")), "verifier schema differs")
            elif benchmark == "aime2025":
                require(str(target["canonical_answer"]).isdigit() and 0 <= int(target["canonical_answer"]) <= 999,
                        "AIME canonical integer domain differs")
            elif benchmark == "zebralogic":
                grid = target["target"]
                require(len(grid["rows"]) == source["answer_spec"]["houses"] and
                        all(len(row) == len(grid["header"]) for row in grid["rows"]), "Zebra target grid shape differs")
            elif benchmark == "supergpqa":
                label = target["answer_letter"]
                require(4 <= len(source["options"]) <= 10 and label in source["answer_spec"]["legal_labels"] and
                        target["answer"] == source["options"][ord(label) - ord("A")], "SuperGPQA answer domain differs")
            else:
                require(isinstance(target["private_test_cases"], str) and target["private_test_cases"] and
                        isinstance(target["metadata"], dict), "LCB opaque payload schema differs")
                fn = target["metadata"].get("func_name")
                require(fn is None or (isinstance(fn, str) and fn), "LCB functional method schema differs")
                mode = "stdin" if fn is None else "functional"
                modes[mode] += 1
                for case in target["public_test_cases"]:
                    require(isinstance(case, dict) and all(isinstance(case.get(name), str) for name in ("input", "output", "testtype")),
                            "LCB public test schema differs")
                    require(case["testtype"] == mode, "LCB public mode differs from metadata")
                public_n += len(target["public_test_cases"])
                private_bytes += len(target["private_test_cases"].encode())
            n += 1
        # A second cheap streaming count catches trailing records without
        # retaining the557MB opaque LCB scoring file in memory.
        require(n == len(inputs) == sum(1 for _ in jsonl(root / "scoring" / (benchmark + "_scoring.jsonl"))),
                "input/scoring count differs")
        results[benchmark] = {"n": n, "identity_order_equal": True, "scoring_schema_loadable": True}
        if benchmark == "livecodebench":
            results[benchmark].update(public_case_n=public_n, opaque_private_bytes=private_bytes,
                                     modes=dict(modes),
                                     private_payload_decoded=False, private_case_schema_verified=False)
    return {"schema": SCHEMA, "total_n": len(rows), "benchmarks": results,
            "supergpqa_prompt": "author five-shot CoT overlay", "new_predictions_created": False,
            "private_or_candidate_execution": False, "labels_used_only_for_schema_and_join": True}
