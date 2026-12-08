"""Build Llama-3.2-3B-Instruct Gate D outputs from the saved native scalar trajectories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
from collections import Counter
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO/"scripts/loopscope/gemma4_gate_d"))
from aggregation import _aggregate
from run_e4b import write_csv
from selector import analyze


ROOT = REPO / ".planning/phase13_2/llama32_3b_instruct"
ASSETS = REPO.parent / "资产"
TABLES = ASSETS / "报告/phase13_2/llama32_3b_instruct/paired_bbh3"
FIGS = ASSETS / "figures/phase13_2/llama32_3b_instruct/paired_bbh3"
EVIDENCE = ROOT / "gate_d_paired_bbh3"
VIEWS = ["P0_paired", "Panswer"]
METRICS = ["entropy", "KL_to_final"]
COLORS = ["#1d678c", "#884c87", "#be6228"]


def load_views():
    coverage = json.loads((ROOT / "attempt01/coverage.json").read_text())
    assert (coverage["model"], coverage["status"], coverage["boundary_count"]) == ("l32", "READBACK_COMPLETE", 29)
    members = {}
    for line in Path(coverage["calibration"]).read_text().splitlines():
        row = json.loads(line)
        assert row["identity"] not in members
        members[row["identity"]] = (row["benchmark"], row["stratum"])
    assert sorted(members) == coverage["ordered_identities"] and len(members) == 366
    data, membership, paired = {}, {}, {}
    for identity, path in zip(coverage["ordered_identities"], coverage["ordered_record_paths"], strict=True):
        record = json.loads(Path(path).read_text())
        assert (record["model"], record["identity"], record["target_gold_loaded"]) == ("l32", identity, False)
        assert members[identity] == (record["benchmark"], record["stratum"])
        membership[identity] = dict(benchmark=record["benchmark"], stratum=record["stratum"])
        data[identity] = {}
        for position, field in [("P0", "p0"), ("Panswer", "panswer")]:
            v = record[field]
            if v is None:
                assert position == "Panswer"
                continue
            arr = np.asarray([v["entropy"], v["kl_to_final"]], dtype=np.float64)
            assert arr.shape == (2,29) and np.isfinite(arr).all() and arr[1,-1] == 0
            data[identity][position] = arr
        if "Panswer" in data[identity]:
            paired[identity] = membership[identity]
    assert sorted(paired) == sorted(coverage["common_p0_panswer_identities"]) and len(paired)==coverage["panswer"]
    missing = set(members.values()) - {members[k] for k in paired}
    assert missing == {("bbh","date_understanding")}
    counts = Counter(members[k] for k in paired)
    assert len(paired)==336
    assert {s:n for (b,s),n in counts.items() if b=="bbh"} == {
        "boolean_expressions":5, "logical_deduction_five_objects":1,
        "tracking_shuffled_objects_five_objects":5}
    sizes = Counter(b for b,s in counts)
    assert sizes == {"bbh":3,"mmlu_pro":14,"gpqa_main":1,"logiqa2":1}
    strata=[]
    for bench,stratum in sorted(set(members.values())):
        n=counts[bench,stratum]
        weight=1/sizes[bench] if n else 0.
        strata.append(dict(benchmark=bench,stratum=stratum,n=n,within_benchmark_weight=weight,
                           macro_stratum_weight=weight/4,macro_identity_weight=weight/(4*n) if n else 0))
    write_csv(TABLES/"weights.csv",strata)
    return _aggregate(paired,data), coverage


def plot(bench, views, results):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for i, name in enumerate(VIEWS):
        n, values = views[name]
        result = results[f"{bench}/{name}"]
        winner = result["selected_start"]
        status = result["decision"] if winner is None else f"Selected [{winner},{winner+4})"
        lo, hi = np.quantile(values["bootstrap"], [.025, .975], axis=0)
        for j, (left, right) in enumerate([(0,28), (9,19)]):
            ax = axes[i,j]
            twin = ax.twinx()
            if j == 0:
                ax.axvspan(9,19,color="#e8e4d9",alpha=.65)
            elif winner is not None:
                ax.axvspan(winner,winner+4,color="#e8e4d9",alpha=.75)
                chosen = next(r for r in result["candidates"] if r["selected"])
                turn = chosen["common_tau"]
                ax.axvline(turn,ls=":",color="#795398")
                ax.text(turn,.94,f" B{turn}",transform=ax.get_xaxis_transform(),color="#795398",fontsize=9)
            x = np.arange(left,right+1)
            for m,(target,color,style) in enumerate([(ax,"#216da2","-"),(twin,"#ce6923","--")]):
                y=values["point"][m,x]
                target.fill_between(x,lo[m,x],hi[m,x],color=color,alpha=.13,lw=0)
                target.plot(x,y,ls=style,color=color,marker="o" if j else None,ms=2.8,lw=1.7)
                target.tick_params(axis="y",colors=color)
                target.set_ylabel(["H (nats)","KL to final (nats)"][m],color=color)
                if j==0:
                    upper = max(np.quantile(v["bootstrap"][:,m,:],.975,axis=0).max() for _,v in views.values())
                    target.set_ylim(0,upper*1.06)
                else:
                    center=y.mean()
                    radius=max(center-lo[m,x].min(),hi[m,x].max()-center)*1.15
                    target.set_ylim(center-radius,center+radius)
            ax.set_xlim(left,right)
            ax.set_xticks(range(left,right+1,2 if j else 6))
            ax.grid(axis="y",alpha=.18)
            ax.set_xlabel("Residual boundary B")
            ax.set_title(f"{name.replace('_',' ')} (n={n})  |  {status}",fontsize=10)
    fig.suptitle(f"Llama-3.2-3B-Instruct  |  paired, BBH 3-task weights  |  {bench.replace('_',' ')}",fontsize=16)
    fig.legend([Line2D([],[],color="#216da2"),Line2D([],[],color="#ce6923",ls="--")],
               ["Entropy H — left axis","KL to final — right axis"],ncol=2,loc="upper center",bbox_to_anchor=(.5,.96))
    fig.text(.5,.015,"Left: B0–B28, shaded candidate domain. Right: B9–B19, shaded selected window. Ribbons: pointwise 95% CI.",ha="center")
    fig.tight_layout(rect=(0,.035,1,.92),h_pad=1.5,w_pad=1.5)
    for ext in ["png","pdf"]:
        fig.savefig(FIGS/f"llama32_3b__{bench}.{ext}",dpi=180)
    plt.close(fig)


def main():
    for path in [TABLES,FIGS,EVIDENCE]:
        path.mkdir(parents=True,exist_ok=True)
    starts = list(range(9, 16))
    paired, coverage = load_views()
    scores, curves, differences, decisions, results = [], [], [], [], {}
    expected = {"bbh":11,"mmlu_pro":58,"logiqa2":249,"gpqa_main":18,"combined":336}
    for bench in paired:
        npair = paired[bench]["n"]
        assert npair == expected[bench]
        views = {"P0_paired":(npair,paired[bench]["P0"]), "Panswer":(npair,paired[bench]["Panswer"])}
        for name,(n,values) in views.items():
            point, boot = values["point"], values["bootstrap"]
            result = analyze(point,boot,starts)
            result["binding"] = "P13_2_LLAMA32_3B_INSTRUCT_PAIRED_BBH3_FULLVOCAB_WIDTH4_MACRO_V1"
            results[f"{bench}/{name}"] = result
            eligible = sum(r["EligibleV3"] for r in result["candidates"])
            decisions.append(dict(benchmark=bench,view=name,n=n,eligible=eligible,decision=result["decision"],start=result["selected_start"],point_winner=result["point_operational_winner"],frequency=result["top_frequency"]))
            local=[]
            for r in result["candidates"]:
                cols={k:v for k,v in r.items() if not isinstance(v,(list,dict))}
                diag=None
                if r["NetPositive"] and all(r[k] is not None for k in ["turn_Q_H","turn_Q_K"]):
                    diag=r["S_RATE"]*(r["turn_Q_H"]*r["turn_Q_K"])**.5
                local.append(dict(benchmark=bench,view=name,n=n,**cols,reasons="|".join(r["v3_failure_reasons"]),diagnostic_score=diag,diagnostic_rank=None))
            for rank,row in enumerate(sorted((x for x in local if x["diagnostic_score"] is not None),key=lambda x:-x["diagnostic_score"]),1):
                row["diagnostic_rank"]=rank
            scores.extend(local)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for m,metric in enumerate(METRICS):
                for b in range(29):
                    curves.append(dict(benchmark=bench,view=name,n=n,metric=metric,boundary=b,mean=point[m,b],low95=lo[m,b],high95=hi[m,b]))
        a,p=paired[bench]["Panswer"],paired[bench]["P0"]
        diff=a["point"]-p["point"]
        lo,hi=np.quantile(a["bootstrap"]-p["bootstrap"],[.025,.975],axis=0)
        for m,metric in enumerate(METRICS):
            for b in range(29):
                differences.append(dict(benchmark=bench,n=npair,metric=metric,boundary=b,Panswer_minus_paired_P0=diff[m,b],low95=lo[m,b],high95=hi[m,b]))
        plot(bench,views,results)
    for filename,rows in [("scores",scores),("curves",curves),("paired",differences),("decisions",decisions)]:
        write_csv(TABLES/f"{filename}.csv",rows)
    (EVIDENCE/"selections.json").write_text(json.dumps(results,allow_nan=False))
    print((TABLES/"decisions.csv").read_text())


if __name__=="__main__":
    main()
