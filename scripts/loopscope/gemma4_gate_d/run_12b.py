"""Build 12B Gate D outputs from the saved native scalar trajectories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregation import _aggregate
from run_e4b import write_csv
from selector import analyze

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / ".planning/phase13_2/gemma4_extension"
ASSETS = REPO.parent / "资产"
TABLES = ASSETS / "报告/phase13_2/gemma4_extension/12b"
FIGS = ASSETS / "figures/phase13_2/gemma4_extension/12b"
EVIDENCE = ROOT / "gate_d/12b"
VIEWS = ["P0_all", "P0_paired", "Panswer"]
METRICS = ["entropy", "KL_to_final"]
COLORS = ["#1d678c", "#884c87", "#be6228"]


def load_views():
    coverage = json.loads((ROOT / "gate_c/12b/attempt01/coverage.json").read_text())
    assert (coverage["model"], coverage["status"], coverage["boundary_count"]) == ("12b", "READBACK_COMPLETE", 49)
    members = {}
    for line in Path(coverage["calibration"]).read_text().splitlines():
        row = json.loads(line)
        assert row["identity"] not in members
        members[row["identity"]] = (row["benchmark"], row["stratum"])
    assert sorted(members) == coverage["ordered_identities"] and len(members) == 366
    data, membership, paired = {}, {}, {}
    for identity, path in zip(coverage["ordered_identities"], coverage["ordered_record_paths"], strict=True):
        record = json.loads(Path(path).read_text())
        assert (record["model"], record["identity"], record["target_gold_loaded"]) == ("12b", identity, False)
        assert members[identity] == (record["benchmark"], record["stratum"])
        membership[identity] = dict(benchmark=record["benchmark"], stratum=record["stratum"])
        data[identity] = {}
        for position, field in [("P0", "p0"), ("Panswer", "panswer")]:
            v = record[field]
            if v is None:
                assert position == "Panswer"
                continue
            arr = np.asarray([v["entropy"], v["kl_to_final"]], dtype=np.float64)
            assert arr.shape == (2,49) and np.isfinite(arr).all() and arr[1,-1] == 0
            data[identity][position] = arr
        if "Panswer" in data[identity]:
            paired[identity] = membership[identity]
    assert sorted(paired) == sorted(coverage["common_p0_panswer_identities"]) and len(paired)==359
    assert set(members.values()) == {members[k] for k in paired}
    assert coverage["panswer_missing_reasons"] == {"truncated":4, "no_final_commitment":3}
    return _aggregate(membership, data, positions=("P0",)), _aggregate(paired, data), coverage


def plot(bench, views, results):
    fig, axes = plt.subplots(2, 2, figsize=(10,7.2), sharex=True, sharey="col")
    for r, viewnames in enumerate([VIEWS[:2], VIEWS[2:]]):
        for m, metric in enumerate(METRICS):
            ax = axes[r,m]
            ax.axvspan(15,33,color="#eeeae1",zorder=0)
            for name in viewnames:
                n, values = views[name]
                color = COLORS[VIEWS.index(name)]
                y = values["point"][m]
                lo,hi = np.quantile(values["bootstrap"][:,m,:],[.025,.975],axis=0)
                result = results[f"{bench}/{name}"]
                start = result["selected_start"]
                decision = f"[{start},{start+4})" if start is not None else result["decision"].replace("ABSTAIN_","").lower().replace("_"," ")
                ax.fill_between(range(49),lo,hi,color=color,alpha=.13,lw=0)
                ax.plot(y, color=color, ls="--" if name=="P0_paired" else "-",lw=1.7,
                        label=f"{name.replace('_',' ')} (n={n}) · {decision}")
                if start is not None:
                    for boundary in [start,start+4]:
                        ax.axvline(boundary,color=color,ls=":",lw=.9)
            ax.set_xlim(0,48)
            ax.set_xticks(range(0,49,6))
            ax.set_ylabel(("Entropy" if m==0 else "KL to final")+" (nats)")
            ax.grid(axis="y",alpha=.2)
            ax.legend(loc="best",fontsize=8,framealpha=.92)
            if r: ax.set_xlabel("Residual boundary B")
    fig.suptitle(f"Gemma 4 12B-it   |   {bench.replace('_',' ')}")
    fig.text(.5,.025,"Shading: candidate domain B15–B33. Ribbons: pointwise 95% bootstrap intervals. Dotted lines: selected endpoints.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.97))
    for ext in ["png","pdf"]:
        fig.savefig(FIGS/f"12b__{bench}.{ext}",dpi=190)
    plt.close(fig)


def main():
    for path in [TABLES,FIGS,EVIDENCE]:
        path.mkdir(parents=True,exist_ok=True)
    candidates = json.loads((ROOT/"gate_a/gemma-4-12B-it/profile_v1/candidates.json").read_text())["candidates"]
    starts = [c["start"] for c in candidates]
    assert starts == list(range(15,30))
    full, paired, coverage = load_views()
    scores, curves, differences, decisions, results = [], [], [], [], {}
    for bench in full:
        na, npair = full[bench]["n"], paired[bench]["n"]
        denominators = coverage if bench=="combined" else coverage["by_benchmark"][bench]
        assert (na,npair)==(denominators["p0"],denominators["panswer"])
        views = {"P0_all":(na,full[bench]["P0"]), "P0_paired":(npair,paired[bench]["P0"]), "Panswer":(npair,paired[bench]["Panswer"])}
        for name,(n,values) in views.items():
            point, boot = values["point"], values["bootstrap"]
            result = analyze(point,boot,starts)
            results[f"{bench}/{name}"] = result
            eligible = sum(r["EligibleV3"] for r in result["candidates"])
            decisions.append(dict(benchmark=bench,view=name,n=n,eligible=eligible,decision=result["decision"],start=result["selected_start"],point_winner=result["point_operational_winner"],frequency=result["top_frequency"]))
            local=[]
            for c,r in zip(candidates,result["candidates"],strict=True):
                cols={k:v for k,v in r.items() if not isinstance(v,(list,dict))}
                diag=None
                if r["NetPositive"] and all(r[k] is not None for k in ["turn_Q_H","turn_Q_K"]):
                    diag=r["S_RATE"]*(r["turn_Q_H"]*r["turn_Q_K"])**.5
                local.append(dict(benchmark=bench,view=name,n=n,**cols,reasons="|".join(r["v3_failure_reasons"]),diagnostic_score=diag,diagnostic_rank=None,
                                  types=",".join(v["attention_type"] for v in c["layers"]),kv_sources=",".join(str(v["kv_source_layer"]) for v in c["layers"]),
                                  loop_check="Gate B bounded precheck" if c["start"]==15 else "untested"))
            for rank,row in enumerate(sorted((x for x in local if x["diagnostic_score"] is not None),key=lambda x:-x["diagnostic_score"]),1):
                row["diagnostic_rank"]=rank
            scores.extend(local)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for m,metric in enumerate(METRICS):
                for b in range(49):
                    curves.append(dict(benchmark=bench,view=name,n=n,metric=metric,boundary=b,mean=point[m,b],low95=lo[m,b],high95=hi[m,b]))
        a,p=paired[bench]["Panswer"],paired[bench]["P0"]
        diff=a["point"]-p["point"]
        lo,hi=np.quantile(a["bootstrap"]-p["bootstrap"],[.025,.975],axis=0)
        for m,metric in enumerate(METRICS):
            for b in range(49):
                differences.append(dict(benchmark=bench,n=npair,metric=metric,boundary=b,Panswer_minus_paired_P0=diff[m,b],low95=lo[m,b],high95=hi[m,b]))
        plot(bench,views,results)
    for filename,rows in [("scores",scores),("curves",curves),("paired",differences),("decisions",decisions)]:
        write_csv(TABLES/f"{filename}.csv",rows)
    (EVIDENCE/"selections.json").write_text(json.dumps(results,allow_nan=False))
    print((TABLES/"decisions.csv").read_text())


if __name__=="__main__":
    main()
