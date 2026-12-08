"""Independent count/score/statistic replay; no extraction or raw re-audit."""
import csv
import json
import math
from pathlib import Path

repo = Path(__file__).resolve().parents[4]
out = repo.parent / "资产/报告/phase13/gate_d_20261103T0215"
rows = json.loads((out / "per_item.json").read_text())
gold = {r["identity"]: r["target"] for r in json.loads((out / "gold_mapping.json").read_text())["mapping"]}
sealed = [json.loads(x) for x in (repo / ".planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl").read_text().splitlines()]
scores = {}
for r in sealed:
    target = gold[r["identity"]]
    # These frozen four BBH tasks have only letter or True/False targets.
    if target.startswith("(") and target.endswith(")"):
        target = target[1:-1]
    assert target in ["A", "B", "C", "D", "E", "F", "True", "False"]
    ex = r["extraction"]
    correct = ex["extraction_status"] in ["ok", "unique_valid"] and ex.get("predicted_label", ex.get("value")) == target
    scores[r["identity"], r["cell_key"]] = correct
assert len(scores) == 3840
assert all(scores[r["identity"], r["arm"]] == r["correct"] for r in rows)
checks = []
for c in json.loads((out / "comparisons.json").read_text()):
    ids = [r["identity"] for r in rows if r["arm"] == c["treatment"] and
           ((c["benchmark"] == "GPQA" and r["stratum"] == "gpqa_main") or
            (c["benchmark"] == "LogiQA" and r["stratum"] == "logiqa2") or
            (c["benchmark"] == "BBH" and r["stratum"] not in ["gpqa_main", "logiqa2"]))]
    w = sum(scores[i, c["treatment"]] and not scores[i, c["reference"]] for i in ids)
    l = sum(scores[i, c["reference"]] and not scores[i, c["treatment"]] for i in ids)
    assert (w, l, len(ids)) == (c["wrong_to_right"], c["right_to_wrong"], c["n"])
    assert abs(100*(w-l)/len(ids) - c["delta_pp"]) < 1e-12
    n = w+l
    exact = min(1., sum(math.factorial(n)/math.factorial(k)/math.factorial(n-k)*(.5**n) for k in range(min(w,l)+1))*2) if n else 1.
    if c["test"] == "mcnemar":
        assert abs(exact-c["p_raw"]) < 1e-12
    else:
        # All four fixed BBH tasks have n=64. Thus macro swap statistic has
        # the same exact null as discordant-pair sign flips; MC should agree.
        se = math.sqrt(exact*(1-exact)/100000)
        assert abs(exact-c["p_raw"]) <= 5*se + 1/100001
    checks.append({"benchmark": c["benchmark"], "treatment": c["treatment"],
                   "reference": c["reference"], "independent_exact_p": exact,
                   "reported_p": c["p_raw"]})
for table in json.loads((out / "summary.json").read_text()):
    strata = {"GPQA": ["gpqa_main"], "LogiQA": ["logiqa2"], "BBH": ["logical_deduction_five_objects", "tracking_shuffled_objects_five_objects", "boolean_expressions", "date_understanding"]}.get(table["benchmark"], [table["benchmark"]])
    subset = [r for r in rows if r["arm"] == table["arm"] and r["stratum"] in strata]
    assert (table["N"], table["C"], table["extractable"]) == (len(subset), sum(r["correct"] for r in subset), sum(r["extractable"] for r in subset))
print(json.dumps({"status": "OK", "independently_scored": len(scores), "comparisons": checks}, indent=2))
