#!/usr/bin/env python3
"""Independent CPU readback of one Gemma calibration model; never scores answers."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def probe(value, position, sequence_length, name, boundaries=43):
    require(isinstance(value, dict), name + " missing")
    require(value.get("prediction_position") == position, name + " prediction role/position mismatch")
    require(value.get("boundary_sequence_lengths") == [sequence_length] * boundaries,
            name + " is not the expected prefill/incremental path")
    require(value.get("final_logit_softcapping") == 30.0, name + " softcap differs")
    for key in ("entropy", "kl_to_final"):
        vector = value.get(key)
        require(isinstance(vector, list) and len(vector) == boundaries and all(finite(x) for x in vector),
                name + "." + key + " must contain finite values for every boundary")
    require(abs(value["kl_to_final"][-1]) <= 1e-8, name + " terminal KL is not zero")
    error = value.get("projection_max_abs")
    require(finite(error) and error >= 0, name + " projection error invalid")


def validate_record(record, row, index, model):
    require(record.get("schema_version") == 1 and record.get("model") == model
            and record.get("model_name") == {"e4b": "gemma-4-E4B-it", "12b": "gemma-4-12B-it"}[model], "record model/schema differs")
    require(record.get("target_gold_loaded") is False, "record label-isolation flag differs")
    for key in ("identity", "benchmark", "stratum"):
        require(record.get(key) == row[key], key + " differs from frozen membership")
    require(not set(record).intersection({"gold", "target_gold", "target_answer", "correctness", "accuracy"}),
            "record contains target/outcome fields")
    inputs, generated = record.get("input_ids"), record.get("generated_ids")
    for name, ids in (("input", inputs), ("generated", generated)):
        require(isinstance(ids, list) and ids and all(type(x) is int and x >= 0 for x in ids),
                name + " IDs invalid")
    require(1 <= len(generated) <= 8192, "generation budget differs")
    require(isinstance(record.get("generated_text"), str), "generated text absent")
    require(record.get("prompt_tokens") == len(inputs), "input length differs from rendered length")
    require(record.get("manifest_index") == index, "manifest index differs")
    require(record.get("resources", {}).get("measured_cache_tokens") == len(inputs) + len(generated) - 1,
            "measured cache length differs from original IDs")
    eos = {1, 106, 50}
    require(type(record.get("truncated")) is bool, "truncated flag absent")
    if record.get("stop_reason") == "eos":
        require(not record["truncated"] and generated[-1] in eos
                and record.get("terminal_token_id") == generated[-1]
                and not eos.intersection(generated[:-1]), "EOS path differs")
    else:
        require(record.get("stop_reason") == "max_new_tokens" and record["truncated"]
                and len(generated) == 8192 and record.get("terminal_token_id") is None
                and not eos.intersection(generated), "truncation path differs")
    probe(record.get("p0"), len(inputs) - 1, len(inputs), "p0", 49 if model == "12b" else 43)
    anchor = record.get("answer_anchor")
    require(isinstance(anchor, dict), "anchor absent")
    status = anchor.get("status")
    if status == "ok":
        token = anchor.get("token_index")
        require(not record["truncated"] and type(token) is int and 0 <= token < len(generated) - 1,
                "answer token is not a generated content token")
        require(type(anchor.get("character_start")) is int and anchor["character_start"] >= 0,
                "answer character offset absent")
        require(type(anchor.get("merged_marker")) is bool, "merged marker evidence absent")
        spec = row.get("answer_spec", {})
        allowed = (spec.get("values") if spec.get("kind") == "literal" else
                   spec.get("labels") or [x["label"] for x in spec.get("options", [])] or row.get("choice_labels") or
                   list("ABCDEFGHIJ"[:len(row.get("options", []))]))
        require(anchor.get("value") in (allowed or []), "answer anchor outside frozen task grammar")
        probe(record.get("panswer"), len(inputs) + token - 1, len(inputs) if token == 0 else 1, "panswer", 49 if model == "12b" else 43)
    else:
        require(status in {"truncated", "no_final_commitment", "ambiguous_commitments",
                           "no_terminal_commitment", "unstable_token_boundary"}, "unknown missing reason")
        require(record.get("panswer") is None and anchor.get("token_index") is None,
                "missing answer was substituted")
        require((status == "truncated") == record["truncated"], "anchor/truncation mismatch")


def verify(model, readback, calibration):
    with calibration.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ordered = [row["identity"] for row in rows]
    require(len(ordered) == len(set(ordered)) == 366, "expected 366 unique ordered members")
    require(all(row.get("target_gold_loaded") is False for row in rows), "calibration not prompt-only")
    require(Counter(row["benchmark"] for row in rows) ==
            {"mmlu_pro": 70, "logiqa2": 256, "gpqa_main": 20, "bbh": 20}, "benchmark membership differs")
    lookup = {row["identity"]: (index, row) for index, row in enumerate(rows)}
    records, sources, copies = {}, {}, 0
    for path in sorted(readback.rglob("records/*.json")):
        record = json.loads(path.read_text())
        identity = record.get("identity")
        require(identity in lookup, "unexpected acquired identity in " + str(path))
        index, row = lookup[identity]
        validate_record(record, row, index, model)
        if identity in records:
            require(records[identity] == record, "conflicting duplicate record: " + identity)
            copies += 1
        else:
            records[identity], sources[identity] = record, str(path)
    require(set(records) == set(ordered), "missing acquisition identities: " + str(len(set(ordered) - set(records))))
    answer = {identity for identity in ordered if records[identity]["panswer"] is not None}

    def coverage(ids):
        return {"expected": len(ids), "p0": len(ids), "panswer": sum(i in answer for i in ids),
                "panswer_missing_reasons": dict(sorted(Counter(records[i]["answer_anchor"]["status"]
                    for i in ids if i not in answer).items())),
                "common_p0_panswer_identities": [i for i in ids if i in answer]}

    benchmarks, strata = {}, {}
    for benchmark in sorted({r["benchmark"] for r in rows}):
        ids = [r["identity"] for r in rows if r["benchmark"] == benchmark]
        benchmarks[benchmark] = coverage(ids)
        strata[benchmark] = {stratum: coverage([r["identity"] for r in rows
            if r["benchmark"] == benchmark and r["stratum"] == stratum])
            for stratum in sorted({r["stratum"] for r in rows if r["benchmark"] == benchmark})}
    return {"status": "READBACK_COMPLETE", "model": model, "boundary_count": 49 if model == "12b" else 43,
            "calibration": str(calibration), "readback": str(readback),
            "ordered_identities": ordered, "ordered_record_paths": [sources[i] for i in ordered],
            "identical_duplicate_copies": copies, **coverage(ordered),
            "by_benchmark": benchmarks, "by_stratum": strata,
            "checks": ["ordered membership", "finite metrics across model boundaries", "terminal KL zero",
                       "stop and anchor status", "original-ID prediction-position alignment"],
            "limitations": ["No model execution or tokenizer rerendering; input IDs are producer evidence.",
                            "No gold, correctness or answer-quality scoring.",
                            "Job, monitor and runtime provenance acceptance is separate."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["e4b", "12b"], required=True)
    parser.add_argument("--readback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.model, args.readback, args.calibration)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({k: report[k] for k in ("status", "model", "p0", "panswer", "boundary_count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
