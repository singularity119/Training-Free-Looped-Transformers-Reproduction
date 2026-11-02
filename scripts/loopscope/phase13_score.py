"""CPU-only sealed Phase 13 scoring; never extracts predictions."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import random
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone

from tflt.loopscope.phase12_scoring import score

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO.parent / "资产"
SEALED = REPO / ".planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl"
PANEL = REPO / ".planning/phase13/gate_a/panel.jsonl"
PACKAGE = ASSETS / "数据/phase12/gate_a_20261026T0910Z/package"
POOL = ASSETS / "数据/phase13/gate_c/restored_20261102/instruct-pool.json"
OSS_BASE = "oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/"
GOLD_URI = OSS_BASE + "d11/20261021T185735Z/inputs/formal/sealed/gpqa_main-gold.jsonl"
CSV_URI = OSS_BASE + "d9/20261021T085801Z/inputs/source/sealed/gpqa-main-56686c06/gpqa_main.csv"
ARMS = ["Native", "LoopK2", "C2", "A", "B", "B-MN"]
BBH = ["logical_deduction_five_objects", "tracking_shuffled_objects_five_objects", "boolean_expressions", "date_understanding"]
FIRST_GOLD_ACCESS = "2026-11-02T18:11:51.449302+00:00"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def oss_text(uri):
    command = ["/Users/singularity/.local/bin/ossutil", "cat", uri, "--endpoint",
               "oss-cn-zhangjiakou.aliyuncs.com", "--retry-times", "0"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    # ossutil v1 appends a timing footer outside the object bytes.
    return re.sub(r"\n\s*\d+(?:\.\d+)?\(s\) elapsed\s*$", "", result.stdout)


def verify_gpqa(gold, source, pool):
    assert len(gold) == len(source) == len(pool) == 448
    assert len({g["identity"] for g in gold}) == 448
    rng = random.Random(20261008)
    columns = ["Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]
    for index, (g, s, p) in enumerate(zip(gold, source, pool)):
        permutation = list(range(4))
        rng.shuffle(permutation)
        assert p["source_index"] == index
        assert g["identity"] == p["identity"]
        assert g["option_source_indices"] == permutation
        assert g["gold_letter"] == "ABCD"[permutation.index(0)]
        assert p["question"] == s["Question"]
        assert p["choices"] == [s[columns[j]] for j in permutation]


def load_gold():
    gpqa = [json.loads(x) for x in oss_text(GOLD_URI).splitlines() if x.strip()]
    source = list(csv.DictReader(io.StringIO(oss_text(CSV_URI))))
    pool = json.loads(POOL.read_text())["rows"]
    verify_gpqa(gpqa, source, pool)
    gold = {g["identity"]: {"target": g["gold_letter"], "source": GOLD_URI,
                            "option_source_indices": g["option_source_indices"]} for g in gpqa}
    for name in ["logiqa2", "bbh"]:
        path = PACKAGE / "scoring" / (name + "_gold.jsonl")
        rows = read_jsonl(path)
        assert len(rows) == {"logiqa2": 1572, "bbh": 6511}[name]
        assert len({r["identity"] for r in rows}) == len(rows)
        for row in rows:
            assert row["identity"] not in gold
            gold[row["identity"]] = {**row, "source": str(path)}
    return gold


def join_scores(sealed, panel, gold):
    assert len(panel) == 640 and len({p["identity"] for p in panel}) == 640
    expected = {(p["identity"], arm) for p in panel for arm in ARMS}
    assert len(sealed) == 3840 and {(r["identity"], r["cell_key"]) for r in sealed} == expected
    by_id = {p["identity"]: p for p in panel}
    result = []
    for row in sealed:
        p = by_id[row["identity"]]
        assert row["panel_index"] == p["panel_index"] and row["stratum"] == p["stratum"]
        raw_rows = read_jsonl(row["raw_record"])
        assert len(raw_rows) == 1
        raw = raw_rows[0]
        assert raw["identity"] == row["identity"] and raw["cell_key"] == row["cell_key"]
        assert raw["status"] == "OK" and not raw["target_gold_loaded"]
        g = gold[row["identity"]]
        ex = row["extraction"]
        ok = ex["extraction_status"] in ["ok", "unique_valid"]
        if row["stratum"] == "gpqa_main":
            prediction = ex.get("predicted_label")
            correct = ok and prediction == g["target"]
        else:
            prediction = ex.get("value")
            scored = score(ex, g["target"], raw)
            assert scored["verification_status"] in ["COMPARED", "NOT_SCORED_EXTRACTION_FAILURE"]
            correct = scored["correct"]
        result.append({"panel_index": p["panel_index"], "identity": row["identity"],
                       "stratum": row["stratum"], "arm": row["cell_key"],
                       "gold": g["target"], "prediction": prediction, "correct": bool(correct),
                       "extractable": ok, "extraction_status": ex["extraction_status"],
                       "truncated": row["truncated"], "generated_tokens": row["generated_token_count"],
                       "prompt_tokens": raw["prompt_token_length"], "elapsed_seconds": raw["elapsed_seconds"],
                       "raw_record": row["raw_record"], "gold_source": g["source"]})
    return result


def summarize(rows):
    return {"N": len(rows), "C": sum(r["correct"] for r in rows),
            "protocol_accuracy": sum(r["correct"] for r in rows)/len(rows),
            "extractable": sum(r["extractable"] for r in rows),
            "extraction_rate": sum(r["extractable"] for r in rows)/len(rows),
            "failure_types": dict(Counter(r["extraction_status"] for r in rows if not r["extractable"])),
            "truncated": sum(r["truncated"] for r in rows),
            "generated_tokens": sum(r["generated_tokens"] for r in rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "sum_worker_seconds_not_gpu_seconds": sum(r["elapsed_seconds"] for r in rows)}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analyze-existing", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    if args.diagnostics_only:
        from tflt.loopscope.phase13_analysis import analyze_diagnostics
        result = analyze_diagnostics(read_jsonl(SEALED))
        assert result["scope"] == {"native_not_applicable": 640, "prefill_rows": 6400,
            "decode_aggregate_rows": 6400, "detailed_spectrum_rows": 480, "cross_step_rows": 240}
        long_rows = result.pop("long_rows")
        for name, values in long_rows.items():
            write_csv(args.output / ("diagnostic_" + name + ".csv"), values)
        write_json(args.output / "diagnostics.json", result)
        print(json.dumps(result["scope"]))
        return
    if args.analyze_existing:
        analyze(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "gold_access.json", {"first_access_utc": FIRST_GOLD_ACCESS,
        "this_run_utc": datetime.now(timezone.utc).isoformat(), "gpqa_gold": GOLD_URI,
        "gpqa_source_csv": CSV_URI, "pool": str(POOL), "local_scoring": str(PACKAGE / "scoring"),
        "initial_probe": "OSS exit0; first JSON decode failed on ossutil timing footer; no scores produced"})
    gold = load_gold()
    panel, sealed = read_jsonl(PANEL), read_jsonl(SEALED)
    rows = join_scores(sealed, panel, gold)
    write_json(args.output / "gold_mapping.json", {"full_gpqa_mapping_verified": 448,
        "selected_gpqa": 128, "selected_logiqa": 256, "selected_bbh": 256,
        "mapping": [{**p, **gold[p["identity"]]} for p in panel]})
    write_csv(args.output / "per_item.csv", rows)
    write_json(args.output / "per_item.json", rows)
    tables = []
    for name, strata in [("GPQA", ["gpqa_main"]), ("LogiQA", ["logiqa2"]), ("BBH", BBH)] + [(s, [s]) for s in BBH]:
        for arm in ARMS:
            selected = [r for r in rows if r["arm"] == arm and r["stratum"] in strata]
            summary = summarize(selected)
            if name == "BBH":
                summary["macro_accuracy"] = sum(summarize([r for r in selected if r["stratum"] == s])["protocol_accuracy"] for s in BBH)/4
                assert summary["macro_accuracy"] == summary["protocol_accuracy"]
            tables.append({"benchmark": name, "arm": arm, **summary})
    write_json(args.output / "summary.json", tables)
    write_csv(args.output / "summary.csv", [{**t, "macro_accuracy": t.get("macro_accuracy")} for t in tables])
    print(json.dumps({"output": str(args.output), "scored": len(rows), "extractable": sum(r["extractable"] for r in rows)}, ensure_ascii=False))


def analyze(output):
    from tflt.loopscope.phase13_scoring import compare, holm_adjust
    rows = json.loads((output / "per_item.json").read_text())
    panel = read_jsonl(PANEL)
    by_pair = {(r["identity"], r["arm"]): r for r in rows}
    comparisons, flips, descriptive = [], [], []
    for benchmark, strata in [("GPQA", ["gpqa_main"]), ("LogiQA", ["logiqa2"]), ("BBH", BBH)]:
        for treatment, reference in [("A", "LoopK2"), ("A", "C2"), ("B", "LoopK2"), ("B", "C2"), ("B", "B-MN"), ("LoopK2", "Native")]:
            pairs = []
            for stratum in strata:
                ids = [p["identity"] for p in panel if p["stratum"] == stratum]
                a = [by_pair[(identity, treatment)]["correct"] for identity in ids]
                b = [by_pair[(identity, reference)]["correct"] for identity in ids]
                pairs.append((a, b))
                for identity, x, y in zip(ids, a, b):
                    flips.append({"benchmark": benchmark, "stratum": stratum, "identity": identity,
                                  "treatment": treatment, "reference": reference,
                                  "transition": ("R" if y else "W") + "->" + ("R" if x else "W")})
            if treatment == "LoopK2":
                n = sum(len(a) for a, b in pairs)
                wr = sum(sum(x and not y for x, y in zip(a, b)) for a, b in pairs)
                rw = sum(sum(y and not x for x, y in zip(a, b)) for a, b in pairs)
                descriptive.append({"benchmark": benchmark, "comparison": "LoopK2-Native", "N": n,
                                    "wrong_to_right": wr, "right_to_wrong": rw, "delta_pp": 100*(wr-rw)/n})
                continue
            result = compare(pairs, method="bbh_permutation" if benchmark == "BBH" else "mcnemar")
            assert abs(result["delta_pp"] - 100*(result["wrong_to_right"]-result["right_to_wrong"])/result["n"]) < 1e-12
            comparisons.append({"benchmark": benchmark, "treatment": treatment, "reference": reference, **result})
    assert len(comparisons) == 15
    for row, adjusted in zip(comparisons, holm_adjust([r["p_raw"] for r in comparisons])):
        row.update(p_holm_15=adjusted, reject_holm_05=adjusted <= .05)
    write_json(output / "comparisons.json", comparisons)
    write_csv(output / "comparisons.csv", [{k: r.get(k) for k in comparisons[-1]} for r in comparisons])
    write_json(output / "loop_native_descriptive.json", descriptive)
    write_csv(output / "transitions.csv", flips)
    sealed = read_jsonl(SEALED)
    examples = []
    # Prospective rule from handoff: first panel row per stratum/status;
    # arm tie uses the fixed ARMS order, never correctness or benefit.
    for stratum in ["gpqa_main", "logiqa2"] + BBH:
        candidates = sorted([r for r in sealed if r["stratum"] == stratum],
                            key=lambda r: (r["panel_index"], ARMS.index(r["cell_key"])))
        for status in sorted({r["extraction"]["extraction_status"] for r in candidates}):
            r = next(r for r in candidates if r["extraction"]["extraction_status"] == status)
            raw = read_jsonl(r["raw_record"])[0]
            examples.append({"stratum": stratum, "status": status, "identity": r["identity"],
                             "arm": r["cell_key"], "raw_record": r["raw_record"],
                             "extraction": r["extraction"], "raw_completion": raw["raw_completion"]})
    write_json(output / "format_examples.json", examples)
    print(json.dumps({"comparisons": comparisons, "descriptive": descriptive}, ensure_ascii=False))


if __name__ == "__main__":
    main()
