"""Freeze paired Panswer reverse and random controls using existing calibration scalars."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts/loopscope/gemma4_gate_d")]
from aggregation import _aggregate
from selector import analyze

MODELS = {
    "qwen35_9b": {
        "saved": "gate_d", "paired": 359, "widths": (10, 19),
        "excluded": {12: "formal P0 reference; paper planned, no Gate E result identified",
                     13: "tested Gate E extension", 15: "formal Panswer reference and tested Gate E"},
        "evidence": ["资产/报告/论文构思与撰写/待补实验配置汇总.md",
                     "资产/报告/phase13_2/qwen35_9b/gate_e_scored_20261204/coverage.json"]},
    "llama32_3b_instruct": {
        "saved": "gate_d_paired_bbh3", "paired": 336, "widths": (9,16),
        "excluded": {12:"historical tested reference",15:"historical tested reference"},
        "evidence": ["资产/报告/phase13_2/llama32_3b_instruct/gate_e_w12_16_5148922",
                     "资产/报告/phase13_2/llama32_3b_instruct/gate_e_w15_19_5138034"]}}


def freeze(model, spec):
    folder = ROOT / model
    coverage = json.loads((folder / "attempt01/coverage.json").read_text())
    ids = set(coverage["common_p0_panswer_identities"])
    assert len(ids) == spec["paired"] == coverage["panswer"]
    membership, data = {}, {}
    for uid, path in zip(coverage["ordered_identities"],coverage["ordered_record_paths"],strict=True):
        if uid not in ids:
            continue
        rec = json.loads(Path(path).read_text())
        assert uid == rec["identity"] and uid not in data and rec["target_gold_loaded"] is False
        membership[uid] = {k:rec[k] for k in ("stratum","benchmark")}
        ans = rec["panswer"]
        data[uid] = {"Panswer":np.asarray([ans["entropy"],ans["kl_to_final"]])}
    assert data.keys() == ids
    bundle = _aggregate(membership,data,positions=("Panswer",))["combined"]["Panswer"]
    point,boot = bundle["point"],bundle["bootstrap"]
    starts = list(range(*spec["widths"]))
    saved = json.loads((folder / spec["saved"] / "selections.json").read_text())["combined/Panswer"]
    forward = analyze(point,boot,starts)
    for key in ("candidates","bootstrap_winners","decision"):
        assert forward[key] == saved[key], (model,key)
    reverse = analyze(-point,-boot,starts)
    rows = []
    for c,original in zip(reverse["candidates"],saved["candidates"],strict=True):
        s,e = c["start"],c["stop_exclusive"]
        assert c["G_H"]==-original["G_H"] and c["G_K"]==-original["G_K"]
        draws = ((boot[:,0,e]-boot[:,0,s])/4 + (boot[:,1,s]-boot[:,1,e])/4)/2
        rows.append(dict(start=s,window=[s,e],strict=c["EligibleV3"],
                         strict_score=c["S_RATE_TURN"] if c["EligibleV3"] else None,
                         fallback_score=float(np.quantile(draws,.05)),reverse_H=c["G_H"],
                         reverse_KL=c["G_K"],LCB_H=c["rate_LCB_H"],LCB_K=c["rate_LCB_K"],
                         Q_H=c["turn_Q_H"],Q_K=c["turn_Q_K"],tau_H=c["tau_H"],tau_K=c["tau_K"],
                         reasons=c["v3_failure_reasons"]))
    eligible_pool = [r for r in rows if r["start"] not in spec["excluded"]]
    ranked = sorted(eligible_pool,key=lambda r:(not r["strict"],-(r["strict_score"] if r["strict"] else r["fallback_score"]),r["start"]))
    chosen = ranked[:2]
    random_pool = sorted(r["start"] for r in ranked[2:])
    sampled = random.Random(20261130).sample(random_pool,2)
    counts = Counter((r["benchmark"],r["stratum"]) for r in membership.values())
    return dict(calibration_model=coverage["model"],coverage_path=str((folder/"attempt01/coverage.json").relative_to(REPO)),
                forward_reference=str((folder/spec["saved"]/"selections.json").relative_to(REPO)),
                position="combined/Panswer",paired_n=len(ids),strata=[[*k,n] for k,n in sorted(counts.items())],
                excluded_windows=[dict(window=[s,s+4],reason=why) for s,why in spec["excluded"].items()],
                exclusion_evidence=spec["evidence"],candidates=rows,reverse_windows=[dict(window=r["window"],
                route="strict" if r["strict"] else "fallback",score=r["strict_score"] if r["strict"] else r["fallback_score"]) for r in chosen],
                random_pool_starts=random_pool,random_windows=[[s,s+4] for s in sampled])


if __name__=="__main__":
    result=dict(date="2026-12-04",indexing="zero-based half-open",width=4,bootstrap_seed=20261116,
                replicates=2000,random_seed=20261130,random_method="Python random.Random(seed).sample(sorted_remaining_starts,2), reset per model",
                selection="EligibleV3 on negated curves; descending strict joint score, then fill vacancies by descending bootstrap 5th percentile of mean reverse H and KL rates; ties by start.",
                aggregation="Equal benchmark weights, equal strata within benchmark, equal identities within stratum. Llama BBH excludes date_understanding and gives 1/3 to each covered task.",
                models={m:freeze(m,c) for m,c in MODELS.items()})
    path=HERE/"freeze.json"
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        with path.open("x") as f:json.dump(result,f,indent=2,ensure_ascii=False)
    for m,d in result["models"].items():
        print(m,d["reverse_windows"],d["random_pool_starts"],d["random_windows"])
