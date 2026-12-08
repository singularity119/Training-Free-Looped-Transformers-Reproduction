"""Generate the five E4B calibration plots and their source and scoring tables."""
import csv
import json
from pathlib import Path

import numpy as np

from aggregation import aggregate
from selector import analyze
from plot import plot


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    repo = Path(__file__).resolve().parents[3]
    root = repo / ".planning/phase13_2/gemma4_extension"
    assets = repo.parent / "资产"
    figs = assets / "figures/phase13_2/gemma4_extension/e4b"
    tables = assets / "报告/phase13_2/gemma4_extension/e4b"
    evidence = root / "gate_d/e4b"
    for path in [figs, tables, evidence]:
        path.mkdir(parents=True, exist_ok=True)
    profile = root / "gate_a/gemma-4-E4B-it/profile_v1"
    candidates = json.loads((profile / "candidates.json").read_text())["candidates"]
    layers = json.loads((profile / "profile.json").read_text())["layers"]
    full = [v["layer"] for v in layers if v["attention_type"] == "full_attention"]
    starts = [c["start"] for c in candidates]
    assert starts == list(range(13, 26))
    batch = aggregate(repo)
    scores, curves, pairs, records, results = [], [], [], [], {}
    for bench, values in batch.items():
        for pos in ["P0", "Panswer"]:
            point, boot = (values[pos][k] for k in ["point","bootstrap"])
            result = analyze(point, boot, starts)
            results[bench+"/"+pos] = result
            lo, hi = np.quantile(boot, [.025,.975], axis=0)
            records.append(dict(benchmark=bench, position=pos, n=values["n"], expected=values["n"],
                                point=point.tolist(), ci_low=lo.tolist(), ci_high=hi.tolist(),
                                decision=result["decision"], selected_start=result["selected_start"]))
            for m, metric in enumerate(["entropy","KL_to_final"]):
                for b in range(len(point[m])):
                    curves.append(dict(benchmark=bench,position=pos,n=values["n"],metric=metric,
                                       boundary=b,mean=point[m,b],low95=lo[m,b],high95=hi[m,b]))
            local = []
            for c, row in zip(candidates, result["candidates"], strict=True):
                assert c["start"] == row["start"]
                diag = None
                if row["NetPositive"] and row["turn_Q_H"] is not None and row["turn_Q_K"] is not None:
                    diag = row["S_RATE"]*(row["turn_Q_H"]*row["turn_Q_K"])**0.5
                local.append(dict(benchmark=bench, position=pos, **{k:row[k] for k in (
                    "window_half_open","G_H","G_K","rate_LCB_H","rate_LCB_K","RateStable","tau_H","tau_K",
                    "turn_Q_H","turn_Q_K","AggregateCommonTurn","S_RATE","S_RATE_TURN","EligibleV3",
                    "point_rank","combined_rank_selection_frequency","selected")},
                    reasons="|".join(row["v3_failure_reasons"]),diagnostic_score=diag,diagnostic_rank=None,
                    types=",".join(v["attention_type"] for v in c["layers"]),
                    kv_sources=",".join(str(v["kv_source_layer"]) for v in c["layers"]),
                    incoming=json.dumps(c["incoming_shared_dependencies"]),outgoing=json.dumps(c["outgoing_shared_dependencies"]),
                    loop_check="Gate B bounded K1/K2" if c["start"]==22 else "untested"))
            ranked = sorted((r for r in local if r["diagnostic_score"] is not None),
                            key=lambda r:-r["diagnostic_score"])
            for rank, r in enumerate(ranked,1):
                r["diagnostic_rank"] = rank
            scores.extend(local)
        delta = values["Panswer"]["point"] - values["P0"]["point"]
        lo,hi = np.quantile(values["Panswer"]["bootstrap"]-values["P0"]["bootstrap"],[.025,.975],axis=0)
        for m,metric in enumerate(["entropy","KL_to_final"]):
            for b in range(len(delta[m])):
                pairs.append(dict(benchmark=bench,n=values["n"],metric=metric,boundary=b,
                                  Panswer_minus_P0=delta[m,b],low95=lo[m,b],high95=hi[m,b]))
    write_csv(tables/"scores.csv",scores)
    write_csv(tables/"curves.csv",curves)
    write_csv(tables/"paired.csv",pairs)
    (evidence/"selections.json").write_text(json.dumps(results,allow_nan=False))
    (figs/"plot_records.json").write_text(json.dumps(records,allow_nan=False))
    plot(records,figs,full)
    for key,r in results.items():
        print(key,r["decision"],r["selected_start"],r["top_frequency"])


if __name__ == "__main__":
    main()
