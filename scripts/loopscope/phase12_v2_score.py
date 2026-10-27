"""Seal fully reviewed v2 anonymous decisions, then score the fixed c1 panel.

The seal command never opens gold or historical per-question scores. Scoring is
admitted only when every applicable anonymous output has a completed decision.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from phase12_v2_extract import read, write, stamp, RULE, REPO, INPUT
from tflt.loopscope.phase12_pipeline import load_inputs, CELLS, BENCHMARKS
from tflt.loopscope.phase12_scoring import score

OLD_ROOT=REPO.parent/"资产/报告/phase12/gate_e_c1_partial_20261027T0215Z"
LABELS=dict(zip(CELLS,["Native","LoopK2","C2","LoopK3","F3"]))


def write_json(path,data):
    with Path(path).open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)


def csv_rows(path,rows,fields):
    with Path(path).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader();w.writerows(rows)


def validate(row,decision):
    assert decision["id"]==row["id"] and decision["rule_version"]==RULE
    assert decision["type"]!="REVIEW_PENDING"
    kind,value=decision["selected_kind"],decision["selected_value"]
    assert (kind is None)==(value is None)
    null_type=decision["type"].startswith("AMBIGUOUS") or decision["type"] in ("NO_COMMITMENT","OPTION_MAPPING_MISSING")
    assert null_type==(value is None)
    spec=row["answer_spec"]
    if value is not None:
        assert isinstance(value,str)
        if spec["kind"]=="native_choice":
            assert kind in ("option","text")
            if kind=="option":assert value in [o["label"] for o in spec["options"]]
        elif spec["kind"]=="literal":
            assert kind=="literal" and value in spec["values"]
        elif spec["kind"]=="bracket_sequence":
            assert kind=="bracket_sequence" and set(value)<=set(")]}> ")
            assert value==" ".join(value.split())
        else:assert kind==spec["kind"]
    start,end=decision["evidence_start"],decision["evidence_end"]
    assert type(start) is int and type(end) is int and 0<=start<end<=len(row["output"])
    assert row["output"][start:end]==decision["evidence"]
    assert all(isinstance(decision.get(k),str) and decision[k].strip() for k in ("reason","method","reviewer"))


def seal(root,evidence):
    root,evidence=Path(root),Path(evidence)
    blind={r["id"]:r for r in read(root/"blind/all.jsonl")}
    assert len(blind)==13623
    decisions=read(root/"review/auto_r4.jsonl")
    review_files=("literal_decisions.jsonl","bracket_decisions.jsonl","bracket_helper_decisions.jsonl",
                  "choice_decisions.jsonl","choice_root_decisions.jsonl","choice_root_long_decisions.jsonl",
                  "choice_script_first_decisions.jsonl","bracket_script_first_decisions.jsonl",
                  "choice_final_helper_decisions.jsonl","choice_tail_helper1_decisions.jsonl",
                  "choice_tail_helper2_decisions.jsonl")
    for file in review_files:
        decisions+=read(root/"review"/file)
    indexed={d["id"]:d for d in decisions}
    assert len(decisions)==len(indexed),"duplicate reviewer decisions"
    missing=set(blind)-set(indexed)
    assert not missing, f"REVIEW_PENDING: {len(missing)}; no unsealing permitted"
    assert set(indexed)==set(blind)
    for key,row in blind.items():validate(row,indexed[key])
    write(root/"sealed/final_decisions.jsonl",[indexed[k] for k in sorted(indexed)])
    receipt=dict(rule_version=RULE,sealed_utc=stamp(),n=13623,math_reused_n=2500,
                 fixed_panel_n=16123,review_pending=0,
                 decision_types=dict(Counter(d["type"] for d in decisions)),
                 methods=dict(Counter(d["method"] for d in decisions)),
                 new_extraction_gold_access=False,historical_exposure="v1 results seen; user requested v2 after v1. Not prospective or never-seen data.",
                 sources=["blind/all.jsonl","review/auto_r4.jsonl"]+["review/"+f for f in review_files],
                 workflow_revision="User requested script-first matching; only conflicts/uncertain commitments require semantic review. Earlier completed blind reviews retained.")
    write_json(root/"sealed/extraction_seal.json",receipt)
    write_json(evidence/"extraction_seal.json",receipt)
    print(json.dumps(receipt,ensure_ascii=False))


def scoring(root,evidence):
    root,evidence=Path(root),Path(evidence)
    receipt=json.loads((root/"sealed/extraction_seal.json").read_text())
    assert receipt["review_pending"]==0 and receipt["n"]==13623
    blind={r["id"]:r for r in read(root/"blind/all.jsonl")}
    decisions={d["id"]:d for d in read(root/"sealed/final_decisions.jsonl")}
    assert set(decisions)==set(blind)
    for key,row in blind.items():validate(row,decisions[key])
    join=read(root/"private/join.jsonl")
    assert len(join)==13623 and {m["id"] for m in join}==set(blind)
    by_pair={(m["canonical_index"],m["cell_key"]):decisions[m["id"]] for m in join}
    assert len(by_pair)==13623
    inputs=load_inputs(INPUT)
    write_json(evidence/"gold_access_started.json",dict(utc=stamp(),seal_utc=receipt["sealed_utc"],
               rule_version=RULE,scope="fixed c1 16123; MATH unchanged reuse",
               historical_exposure=True))
    # Both native gold and old scored records are outcome sources; neither is
    # opened by preparation, extraction, review or seal.
    gold={r["identity"]:r for b in BENCHMARKS for r in read(INPUT.parent/"scoring"/(b+"_gold.jsonl"))}
    old=read(OLD_ROOT/"per_question_scores_r3.jsonl")
    assert len(old)==16123
    assert sum(r["benchmark"]=="math500" for r in old)==2500
    assert {(r["canonical_index"],r["cell_key"]) for r in old if r["benchmark"]!="math500"}==set(by_pair)
    result=[]
    for previous in old:
        i,cell=previous["canonical_index"],previous["cell_key"]
        row=inputs[i]
        assert row["identity"]==previous["identity"]
        source=gold[row["identity"]]
        assert previous["source_target"]==source["target"]
        if row["benchmark"]=="math500":
            new=dict(previous,v1_correct=previous["correct"],v1_extraction=previous["extraction"],
                     review_method="MATH_UNCHANGED_REUSE",rule_version="v1_math_unchanged")
        else:
            d=by_pair[(i,cell)]
            extraction=dict(extraction_status="ok" if d["selected_value"] is not None else d["type"],
                            kind=d["selected_kind"],value=d["selected_value"])
            scored=score(extraction,source["target"],row)
            new=dict(previous,extraction=extraction,**scored,v1_correct=previous["correct"],
                     v1_extraction=previous["extraction"],review_method=d["method"],
                     rule_version=RULE,anonymous_id=d["id"],review_decision=d)
        result.append(new)
    assert len({(r["canonical_index"],r["cell_key"]) for r in result})==16123
    write(root/"per_question_scores_v2.jsonl",result)
    configs=[]
    for benchmark in BENCHMARKS:
        for cell in CELLS:
            rows=[r for r in result if r["benchmark"]==benchmark and r["cell_key"]==cell]
            n=len(rows);v1=sum(r["v1_correct"] for r in rows);v2=sum(r["correct"] for r in rows)
            configs.append(dict(benchmark=benchmark,cell_key=cell,cell=LABELS[cell],n=n,
                    v1_correct=v1,v2_correct=v2,v1_accuracy_pct=100*v1/n,v2_accuracy_pct=100*v2/n,
                    net_scoring_recovery_pp=100*(v2-v1)/n,
                    v1_wrong_v2_right=sum(r["correct"] and not r["v1_correct"] for r in rows),
                    v1_right_v2_wrong=sum(r["v1_correct"] and not r["correct"] for r in rows),
                    v2_clear=sum(r["extraction_status"]=="ok" for r in rows),
                    statuses=dict(Counter(r["extraction_status"] for r in rows)),
                    verification=dict(Counter(r["verification_status"] for r in rows))))
    pairs=[]
    for benchmark in BENCHMARKS:
        for left,right in [("current_t_k2_l05","native"),("current_t_k2_l05","loop_k2"),
                           ("fixed_t0_k3_l09","native"),("fixed_t0_k3_l09","loop_k3")]:
            a={r["identity"]:r for r in result if r["benchmark"]==benchmark and r["cell_key"]==left}
            b={r["identity"]:r for r in result if r["benchmark"]==benchmark and r["cell_key"]==right}
            common=a.keys()&b.keys();n=len(common)
            ac=sum(a[k]["correct"] for k in common);bc=sum(b[k]["correct"] for k in common)
            pairs.append(dict(benchmark=benchmark,contrast=LABELS[left]+"−"+LABELS[right],intersection_n=n,
                  left_correct=ac,right_correct=bc,delta_pp=100*(ac-bc)/n,
                  wrong_to_right=sum(a[k]["correct"] and not b[k]["correct"] for k in common),
                  right_to_wrong=sum(b[k]["correct"] and not a[k]["correct"] for k in common)))
    tasks=[]
    totals=Counter(r["task"] for r in inputs if r["benchmark"]=="bbh")
    for task,full_n in sorted(totals.items()):
        for cell in CELLS:
            rows=[r for r in result if r["task"]==task and r["cell_key"]==cell]
            tasks.append(dict(task=task,cell=LABELS[cell],n=len(rows),full_n=full_n,
                              v1_correct=sum(r["v1_correct"] for r in rows),v2_correct=sum(r["correct"] for r in rows)))
    write_json(root/"summary_v2.json",dict(status="PARTIAL_INTERIM_POST_V1_USER_REVISION",rule_version=RULE,
               utc=stamp(),configs=configs,paired_descriptive=pairs,bbh_tasks=tasks,seal=receipt))
    csv_rows(root/"accuracy_v1_v2.csv",configs,["benchmark","cell","n","v1_correct","v2_correct","v1_accuracy_pct",
               "v2_accuracy_pct","net_scoring_recovery_pp","v1_wrong_v2_right","v1_right_v2_wrong","v2_clear"])
    csv_rows(root/"paired_descriptive_v2.csv",pairs,list(pairs[0]))
    csv_rows(root/"bbh_task_coverage_v2.csv",tasks,list(tasks[0]))
    csv_rows(root/"per_question_v1_v2.csv",result,["identity","canonical_index","benchmark","task","cell_key",
             "v1_correct","correct","extraction_status","verification_status","anonymous_id","review_method"])
    write_json(evidence/"scoring_complete.json",dict(utc=stamp(),n=len(result),scorer_core_unchanged=True,
                math_2500_results_reused=True,denominator_and_membership_exact=True))
    print(json.dumps(dict(configs=configs,paired_descriptive=pairs),ensure_ascii=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("command",choices=["seal","score"])
    p.add_argument("--root",required=True);p.add_argument("--evidence",required=True);a=p.parse_args()
    {"seal":seal,"score":scoring}[a.command](a.root,a.evidence)
