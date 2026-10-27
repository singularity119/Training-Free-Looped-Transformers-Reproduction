"""Gate E's explicitly authorized c1 PARTIAL_INTERIM sidecar.

This does not create a phase12 full seal or change acquisition/scoring rules.
The seal command never reads gold. Score consumes only the sealed extractions.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

from tflt.loopscope.phase12_pipeline import (
    BENCHMARKS, CELLS, COUNTS, load_inputs, selected_cells,
)
from tflt.loopscope.phase12_scoring import extract, math_versions, score

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO.parent / "资产"
DATA = ASSETS / "数据/phase12/gate_a_20261026T0910Z/package"
RECOVERY = REPO / ".planning/phase12/gate_c_recovery_c1_20261027_r1"
SOURCE = "oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/c1_20261026T154500Z/runs"
LABELS = dict(zip(CELLS, ("Native", "LoopK2", "C2", "LoopK3", "F3")))
BBH_N = dict(zip(CELLS, (1154, 1154, 1153, 1152, 1150)))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def provenance():
    commands = ["git status --short --branch", "git rev-parse --abbrev-ref HEAD",
                "git rev-parse HEAD", "git rev-parse --show-toplevel",
                "git merge-base --is-ancestor 4f59bd93eca4da3cbf458a93508f91c5b23912bc HEAD"]
    results = []
    for command in commands:
        result = subprocess.run(command.split(), cwd=REPO, capture_output=True, text=True)
        assert result.returncode == 0, (command, result.stderr)
        results.append(dict(command=command, exit_code=result.returncode, stdout=result.stdout))
    assert results[1]["stdout"].strip() == "loopscope"
    assert results[3]["stdout"].strip() == str(REPO)
    return results


def seal(args):
    starting = provenance()
    evidence, output = Path(args.evidence), Path(args.output)
    evidence.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    write_json(evidence / "starting_provenance.json", starting)
    inputs = load_inputs(DATA / "inference")
    recovery = json.loads((RECOVERY / "recovery.json").read_text())
    pairs = json.loads((RECOVERY / "successful_pairs.json").read_text())
    expected = {(r["canonical_index"], r["cell_key"]) for r in pairs}
    missing = {(r["canonical_index"], r["cell_key"])
               for r in json.loads((RECOVERY / "missing.json").read_text())}
    population = {(i, cell) for i in range(len(inputs)) for cell in CELLS}
    assert len(expected) == len(pairs) == recovery["recovered"] == 16123
    assert len(missing) == recovery["missing"] == 26792
    assert not expected & missing and expected | missing == population
    cells = selected_cells()

    def worker(rank):
        uri = SOURCE + "/worker-%02d/records.jsonl" % rank
        command = ["/Users/singularity/.local/bin/ossutil", "cat", uri, "--quiet",
                   "--endpoint", "oss-cn-zhangjiakou.aliyuncs.com", "--retry-times", "0",
                   "--connect-timeout", "5", "--read-timeout", "60"]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        records, seen = [], set()
        for line_number, line in enumerate(process.stdout, 1):
            assert line.endswith(b"\n"), (rank, line_number, "partial line")
            raw = json.loads(line)
            assert raw["status"] == "OK"
            i, cell = raw["canonical_index"], raw["cell_key"]
            pair = (i, cell)
            assert pair in expected and pair not in seen
            row = inputs[i]
            assert raw["identity"] == row["identity"]
            assert raw["benchmark"] == row["benchmark"] and raw["task"] == row["task"]
            assert raw["rank"] == rank and raw["world_size"] == 16
            assert (i * 5 + CELLS.index(cell)) % 16 == rank
            assert raw["cell"] == cells[cell] and raw["seed"] == 20261026 + i
            assert raw["target_gold_loaded"] is False
            assert isinstance(raw["extraction"], dict) and isinstance(raw["raw_completion"], str)
            assert len(raw["generated_token_ids"]) == raw["generated_token_count"] <= 8192
            assert raw["input_token_ids"] and len(raw["input_token_ids"]) == raw["prompt_token_length"]
            fields = ("identity", "canonical_index", "benchmark", "task", "cell_key", "status",
                      "extraction", "raw_completion", "generated_token_count", "prompt_token_length",
                      "elapsed_seconds", "target_gold_loaded")
            record = {key: raw[key] for key in fields}
            record.update(source_uri=uri, source_line=line_number,
                          generation_end={key: value for key, value in raw.items()
                                          if key in ("finish_reason", "stop_reason", "eos", "truncated",
                                                     "eos_reached", "budget_exhausted", "hit_max_new_tokens")},
                          last_generated_token_id=raw["generated_token_ids"][-1],
                          at_8192=raw["generated_token_count"] == 8192)
            records.append(record)
            seen.add(pair)
        error = process.stderr.read().decode()
        exit_code = process.wait()
        assert exit_code == 0, (uri, exit_code, error[-500:])
        print(json.dumps(dict(rank=rank, n=len(records), exit_code=exit_code)), flush=True)
        return records, dict(command=command, exit_code=exit_code, n=len(records))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        workers = list(pool.map(worker, range(16)))
    records = [record for items, _ in workers for record in items]
    observed = {(r["canonical_index"], r["cell_key"]) for r in records}
    assert len(records) == len(observed) == 16123 and observed == expected
    counts = collections.Counter((r["benchmark"], r["cell_key"]) for r in records)
    for benchmark in BENCHMARKS:
        for cell in CELLS:
            assert counts[benchmark, cell] == (BBH_N[cell] if benchmark == "bbh" else COUNTS[benchmark])
    records.sort(key=lambda r: (r["canonical_index"], CELLS.index(r["cell_key"])))
    seal_path = output / "blind_partial_seal.jsonl"
    with seal_path.open("x") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    assert len(jsonl(seal_path)) == 16123
    receipt = dict(schema="loopscope.phase12.gate_e.partial_interim.v1", status="PARTIAL_INTERIM",
                   sealed_utc=now(), target_gold_loaded=False, full_phase_seal=False, n=16123,
                   membership_exact=True, original_extractions_reused=True,
                   source=SOURCE, recovery=str(RECOVERY), blind_seal=str(seal_path),
                   counts=[dict(benchmark=b, cell_key=c, n=counts[b, c]) for b in BENCHMARKS for c in CELLS],
                   commands=[result for _, result in workers])
    write_json(evidence / "partial_seal_receipt.json", receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k != "commands"}), flush=True)


def synthetic(args):
    versions = math_versions()
    row = dict(benchmark="math500")
    extraction = extract(row, r"Intermediate \boxed{7}, final \boxed{\frac{1}{2}}")
    result = score(extraction, "0.5", row)
    assert result["correct"] is True and result["verification_status"] == "PARSED"
    receipt = dict(versions=versions, python=sys.version, case="synthetic final box 1/2 equals 0.5",
                   result=result, exit_code=0, utc=now())
    write_json(Path(args.evidence) / ("synthetic_check_" + args.attempt + ".json"), receipt)
    print(json.dumps(receipt), flush=True)


def score_one(item):
    record, row, target = item
    return {**record, "source_target": target, **score(record["extraction"], target, row)}


def run_score(args):
    provenance()
    evidence, output = Path(args.evidence), Path(args.output)
    seal_receipt = json.loads((evidence / "partial_seal_receipt.json").read_text())
    assert seal_receipt["membership_exact"] and seal_receipt["n"] == 16123
    assert not seal_receipt["target_gold_loaded"] and not seal_receipt["full_phase_seal"]
    records = jsonl(seal_receipt["blind_seal"])
    expected = {(r["canonical_index"], r["cell_key"])
                for r in json.loads((RECOVERY / "successful_pairs.json").read_text())}
    assert len(records) == 16123 and {(r["canonical_index"],r["cell_key"]) for r in records} == expected
    inputs = load_inputs(DATA / "inference")
    versions = math_versions()
    # Write the irreversible information-unsealing boundary before opening any gold.
    write_json(evidence / ("gold_access_started_" + args.attempt + ".json"), dict(
        utc=now(), previous_partial_seal_utc=seal_receipt["sealed_utc"],
        authority="GATE_E_GO; fixed c1 recovered 16123; user-requested PARTIAL_INTERIM",
        paths=[str(DATA / "scoring" / (b + "_gold.jsonl")) for b in BENCHMARKS],
        versions=versions, python=sys.version))
    gold = {}
    for benchmark in BENCHMARKS:
        for row in jsonl(DATA / "scoring" / (benchmark + "_gold.jsonl")):
            assert row["identity"] not in gold
            gold[row["identity"]] = row
    assert len(gold) == 8583
    items = []
    previous = jsonl(args.resume_scores) if args.resume_scores else []
    previous_by_pair = {(r["canonical_index"],r["cell_key"]): r for r in previous}
    assert len(previous_by_pair) == len(previous)
    assert set(previous_by_pair) <= expected
    for record in records:
        row = inputs[record["canonical_index"]]
        source = gold[record["identity"]]
        assert row["identity"] == source["identity"] == record["identity"]
        # Published gold rows carry identity/target/source_answer only. Benchmark
        # and task come from the canonical inference row, joined by full identity.
        assert record["benchmark"] == row["benchmark"] and record["task"] == row["task"]
        pair = (record["canonical_index"],record["cell_key"])
        if pair in previous_by_pair:
            saved = previous_by_pair[pair]
            assert all(saved[key] == value for key,value in record.items())
            assert saved["source_target"] == source["target"] and type(saved["correct"]) is bool
        else:
            items.append((record, row, source["target"]))
    # Each CPU worker calls the unmodified scorer from its main thread. Keeping
    # multiprocessing child lifecycle state separate avoids threaded spawn races.
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn")) as pool:
        with (output / ("per_question_scores_" + args.attempt + ".jsonl")).open("x") as handle:
            for result in previous:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            for index, result in enumerate(pool.map(score_one, items), len(previous)+1):
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                if index % 500 == 0:
                    handle.flush()
                    print(json.dumps(dict(scored=index, total=len(items), utc=now())), flush=True)
    write_json(evidence / "scoring_complete.json", dict(utc=now(), n=len(items),
               total_n=len(records), reused_saved_scores=len(previous), attempt=args.attempt,
               workers=args.workers, dispatch="spawn ProcessPoolExecutor main-thread score",
               score="tflt.loopscope.phase12_scoring.score", versions=versions))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("command", choices=("seal", "synthetic", "score"))
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempt", default="r2")
    parser.add_argument("--resume-scores")
    args = parser.parse_args()
    {"seal": seal, "synthetic": synthetic, "score": run_score}[args.command](args)


if __name__ == "__main__":
    main()
