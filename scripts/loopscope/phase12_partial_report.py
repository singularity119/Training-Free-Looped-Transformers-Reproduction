"""Describe already scored Gate E c1 records; no inference or re-extraction."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import re

from phase12_partial_score import (
    BENCHMARKS, CELLS, COUNTS, DATA, LABELS, RECOVERY, jsonl, now, provenance, write_json,
)
from tflt.loopscope.phase12_pipeline import load_inputs


def table(headers, rows):
    return "\n".join(["| " + " | ".join(map(str, headers)) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def write_csv(path, fields, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def length_summary(values):
    values = sorted(values)
    def quantile(q):
        position = (len(values) - 1) * q
        low = int(position)
        return values[low] + (position-low) * (values[min(low+1, len(values)-1)]-values[low])
    return dict(min=min(values), mean=sum(values)/len(values), p50=quantile(.5),
                p95=quantile(.95), p99=quantile(.99), max=max(values))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()
    provenance()
    output, evidence = Path(args.output), Path(args.evidence)
    complete = json.loads((evidence / "scoring_complete.json").read_text())
    seal = json.loads((evidence / "partial_seal_receipt.json").read_text())
    access = json.loads((evidence / "gold_access_started_r2.json").read_text())
    scores_name = "per_question_scores_" + complete["attempt"] + ".jsonl"
    records = jsonl(output / scores_name)
    expected = {(r["canonical_index"],r["cell_key"])
                for r in json.loads((RECOVERY / "successful_pairs.json").read_text())}
    assert len(records) == len(expected) == 16123
    assert {(r["canonical_index"],r["cell_key"]) for r in records} == expected
    assert seal["sealed_utc"] < access["utc"] <= complete["utc"]
    assert all(type(r["correct"]) is bool for r in records)
    inputs = load_inputs(DATA / "inference")
    task_totals = collections.Counter(r["task"] for r in inputs if r["benchmark"] == "bbh")
    summaries = []
    for benchmark in BENCHMARKS:
        for cell in CELLS:
            group = [r for r in records if r["benchmark"] == benchmark and r["cell_key"] == cell]
            extraction = collections.Counter(r["extraction_status"] for r in group)
            verification = collections.Counter(r["verification_status"] for r in group)
            assert sum(extraction.values()) == sum(verification.values()) == len(group)
            correct = sum(r["correct"] for r in group)
            assert correct <= extraction["ok"]
            summary = dict(benchmark=benchmark, cell=LABELS[cell], cell_key=cell, n=len(group),
                           correct=correct, accuracy_percent=100*correct/len(group),
                           full_n=COUNTS[benchmark], extraction_counts=dict(extraction),
                           verification_counts=dict(verification),
                           extraction_failure_n=len(group)-extraction["ok"],
                           ambiguous_n=sum(n for status,n in extraction.items() if "ambiguous" in status),
                           truncated_n=sum(r["generation_end"]["truncated"] for r in group),
                           eos_n=sum(r["generation_end"]["eos_reached"] for r in group),
                           at_8192_n=sum(r["at_8192"] for r in group),
                           token_length=length_summary([r["generated_token_count"] for r in group]),
                           elapsed_seconds_sum=sum(r["elapsed_seconds"] for r in group))
            if benchmark == "logiqa2":
                summary["bare_letter_payload_n"] = sum(
                    bool(r["extraction"].get("final_payloads")) and
                    all(re.fullmatch(r"\s*[A-D]\s*", p) for p in r["extraction"]["final_payloads"])
                    for r in group)
            summaries.append(summary)
    tasks = []
    for task, full_n in sorted(task_totals.items()):
        for cell in CELLS:
            group = [r for r in records if r["benchmark"] == "bbh" and
                     r["task"] == task and r["cell_key"] == cell]
            n, correct = len(group), sum(r["correct"] for r in group)
            tasks.append(dict(task=task, cell=LABELS[cell], cell_key=cell, n=n, full_n=full_n,
                              correct=correct, accuracy_percent=100*correct/n if n else None))
    deltas = []
    comparisons = (("current_t_k2_l05", "native"), ("current_t_k2_l05", "loop_k2"),
                   ("fixed_t0_k3_l09", "native"), ("fixed_t0_k3_l09", "loop_k3"))
    for benchmark in BENCHMARKS:
        for left, right in comparisons:
            a = {r["identity"]:r for r in records if r["benchmark"]==benchmark and r["cell_key"]==left}
            b = {r["identity"]:r for r in records if r["benchmark"]==benchmark and r["cell_key"]==right}
            common = a.keys() & b.keys()
            a_correct, b_correct = sum(a[i]["correct"] for i in common), sum(b[i]["correct"] for i in common)
            delta = dict(benchmark=benchmark, contrast=LABELS[left]+"−"+LABELS[right],
                         intersection_n=len(common), left_n=len(a), right_n=len(b),
                         left_correct=a_correct, right_correct=b_correct,
                         delta_pp=100*(a_correct-b_correct)/len(common),
                         wrong_to_right=sum(a[i]["correct"] and not b[i]["correct"] for i in common),
                         right_to_wrong=sum(b[i]["correct"] and not a[i]["correct"] for i in common),
                         descriptive_only=True)
            deltas.append(delta)
    for cell in CELLS:
        summary = next(s for s in summaries if s["benchmark"]=="bbh" and s["cell_key"]==cell)
        assert sum(t["n"] for t in tasks if t["cell_key"]==cell)==summary["n"]
        assert sum(t["correct"] for t in tasks if t["cell_key"]==cell)==summary["correct"]
    result = dict(status="PARTIAL_INTERIM", utc=now(), n=16123, summaries=summaries,
                  bbh_tasks=tasks, paired_descriptive_deltas=deltas,
                  seal_utc=seal["sealed_utc"], first_gold_access_utc=json.loads(
                      (evidence / "gold_access_started.json").read_text())["utc"],
                  scoring_complete_utc=complete["utc"], versions=complete["versions"],
                  statistics="No confidence intervals, p-values, Holm tests, or BBH macro computed")
    assert result["seal_utc"] < result["first_gold_access_utc"]
    write_json(output / "summary.json", result)
    write_csv(output / "accuracy.csv", ["benchmark","cell","correct","n","accuracy_percent","full_n",
              "extraction_failure_n","ambiguous_n","truncated_n","eos_n","at_8192_n"], summaries)
    write_csv(output / "bbh_task_coverage.csv", ["task","cell","correct","n","full_n","accuracy_percent"], tasks)
    write_csv(output / "paired_descriptive_deltas.csv", ["benchmark","contrast","intersection_n","left_n",
              "right_n","left_correct","right_correct","delta_pp","wrong_to_right","right_to_wrong"], deltas)
    write_csv(output / "per_question_scores.csv", ["identity","canonical_index","benchmark","task","cell_key",
              "source_target","correct","extraction_status","verification_status","generated_token_count",
              "prompt_token_length","at_8192","source_uri","source_line"], records)
    status_rows = []
    for s in summaries:
        for category in ("extraction_counts","verification_counts"):
            for status,n in s[category].items():
                status_rows.append(dict(benchmark=s["benchmark"],cell=s["cell"],category=category,status=status,n=n))
    write_csv(output / "status_counts.csv", ["benchmark","cell","category","status","n"], status_rows)
    lines = ["# Phase 12 Gate E：c1 中途准确率（PARTIAL_INTERIM）", "",
             "这是用户明确请求的中途解封，仅覆盖 c1 已恢复的固定 16,123 条记录。LogiQA 与 MATH 的五组完整；BBH 仅有各组已保存的子集。没有读取 c2 新预测，没有根据结果改变推理、候选、提示、8192 预算或继续运行决定。Gate E 完成不代表 C、D 或 Phase 12 完成。", "",
             "模型为 Qwen/Qwen3-4B-Instruct-2507，五组共用实际 OSS 副本与 tokenizer；来源状态仍为 UNVERIFIED_OSS_COPY。五组为 Native、LoopK2、C2（current_t K2 strength0.5）、LoopK3、F3（fixed_t0 K3 strength0.9）。数值与评分核心未修改。", "",
             "先逐条核对旧 c1 raw 的身份、固定 cell/seed、16-worker 分片、成功集合及原有盲 extraction；全部封存后才读取 gold。没有重提取，也没有生成全量 phase seal。所有无答案、格式失败、歧义、解析失败与 timeout 均留在原分母。", "",
             f"封存 UTC：{result['seal_utc']}；首次读取 gold UTC：{result['first_gold_access_utc']}；评分完成 UTC：{result['scoring_complete_utc']}。", ""]
    for benchmark,title in (("logiqa2","LogiQA 2.0：五组完整"),("math500","MATH-500：五组完整"),("bbh","BBH：部分样本 micro 描述")):
        lines += ["## " + title, "", table(["组别","正确数","实际 N","accuracy","提取失败","截断"],
                   [[s["cell"],s["correct"],s["n"],f"{s['accuracy_percent']:.4f}%",s["extraction_failure_n"],s["truncated_n"]]
                    for s in summaries if s["benchmark"]==benchmark]), ""]
        if benchmark == "logiqa2":
            lines += ["LogiQA 冻结格式只接受完整独立行 `Answer: (X)`。原始回答中常见 `Answer: X`，原有盲提取将其记为 invalid_answer；这里保留该结果。下表的裸字母计数仅描述已保存 final_payloads，不对答案进行重新提取或重评分。因此当前低分同时受到输出格式遵循的显著影响，不能直接视作推理能力测量。", "",
                      table(["组别","裸字母 final_payloads 条数"],[[s["cell"],s["bare_letter_payload_n"]] for s in summaries if s["benchmark"]==benchmark]), ""]
        if benchmark == "bbh":
            lines += ["以上不是完整 6,511 题 BBH 成绩，也不是 27 任务等权 macro。各组已保存集合不同，不能直接将各自 micro accuracy 的差视作方法收益。缺失任务/样本未计为零，也未以缩小套件的 macro 冒充完整 BBH。", ""]
    lines += ["## 四项预声明比较：仅描述性百分点差", "",
              "下表逐比较仅使用双方共同 identity。LogiQA/MATH 为完整同题面板；BBH 为中断保存形成的选择子集，缺失并非随机抽样，交集结果不支持全 BBH 外推。没有计算 CI、p 值、12 项 Holm 或最终显著性。", "",
              table(["benchmark","比较","交集 N","左/右正确数","delta pp","错→对 / 对→错"],
                    [[d["benchmark"],d["contrast"],d["intersection_n"],f"{d['left_correct']}/{d['right_correct']}",
                      f"{d['delta_pp']:+.4f}",f"{d['wrong_to_right']}/{d['right_to_wrong']}"] for d in deltas]), "",
              "## BBH 全部原生任务的实际覆盖", "",
              "每格为正确数/实际 N；零覆盖格保留 0/0，表示尚无评分记录。源任务全量分母单列。", "",
              table(["原生任务","全量 N"]+[LABELS[c] for c in CELLS],
                    [[task,full_n]+[f"{next(t['correct'] for t in tasks if t['task']==task and t['cell_key']==c)}/{next(t['n'] for t in tasks if t['task']==task and t['cell_key']==c)}" for c in CELLS]
                     for task,full_n in sorted(task_totals.items())]), "",
              "## 生成长度与结束状态", "",
              "长度单位为生成 token；截断和 EOS 使用 c1 保存的独立状态。8192 表示实际到预算长度，与提取失败分别计数。wall time 为各条生成耗时相加，不能当作全任务墙钟或 GPU-hours。", "",
              table(["benchmark","组别","mean","p50","p95","p99","max","EOS","8192","生成耗时和 s"],
                    [[s["benchmark"],s["cell"],f"{s['token_length']['mean']:.1f}",s["token_length"]["p50"],
                      f"{s['token_length']['p95']:.1f}",f"{s['token_length']['p99']:.1f}",s["token_length"]["max"],
                      s["eos_n"],s["at_8192_n"],f"{s['elapsed_seconds_sum']:.1f}"] for s in summaries]), "",
              "## 全部分状态计数", "",
              table(["benchmark","组别","类别","状态","N"],[[r["benchmark"],r["cell"],r["category"],r["status"],r["n"]] for r in status_rows]), "",
              "## 复核与限制", "",
              "冻结 scorer：`src/tflt/loopscope/phase12_scoring.py::score`。MATH 每题仍在独立 spawn 子进程内运行，保留 5 秒库内与 15 秒外层包络；最终 CPU 4 个独立进程各自主线程调用原 score。依赖："+json.dumps(complete["versions"],ensure_ascii=False)+"。一个合成 final-box 等价 case 已通过。分母、身份集合、提取状态与验证状态加总均已核对。", "",
              "本侧脚本首次按错误假设访问 gold 的 benchmark/task 字段，在计分前 KeyError 退出；已依据发布 schema 改为完整 identity join，仅 benchmark/task 取 canonical inference 行。其后 4 线程并发调用 spawn 遇 Python 子进程生命周期 close 错误，已改为独立 spawn ProcessPool，冻结 score 未改。第二次尝试已写成功的 "+str(complete["reused_saved_scores"])+" 条评分原样复用，仅补未计分记录；失败输出与日志保留。scorer、提取规则、gold 和原有 extraction 均未更改，没有把失败尝试隐藏成首次成功。", "",
              "原生重复和标注冲突保持不变：LogiQA 14 组/14 额外重复行，4 组原生 ID 冲突以行序区分；BBH 4 组/4 额外重复行，causal_judgement 两组同题面反标签。源题面缺陷（ruin_names、snarks、movie_recommendation）沿冻结规则处理，不修标签、不删题。BBH 当前子集的覆盖在上表直接披露。", "",
              "本 Gate 未运行 GPU/HPC/SSH/VPN/浏览器，未提交、取消或改变任何推理作业/monitor，未写 OSS，未给 C 发送成绩，未修改数值/评分核心与 C worker/launcher。未计算跨 benchmark 总 acc。", "",
              "同目录工件：`accuracy.csv`、`paired_descriptive_deltas.csv`、`bbh_task_coverage.csv`、`status_counts.csv`、`per_question_scores.csv`、`"+scores_name+"`（最终完整评分，含 raw completion、原有 extraction、原生 target、correct 与来源行）、`per_question_scores.jsonl`（第二次失败尝试的部分输出，非最终结果）、`blind_partial_seal.jsonl`、`summary.json`。机器证据位于 `"+str(evidence.resolve())+"`。", ""]
    with (output / "REPORT.md").open("x") as handle:
        handle.write("\n".join(lines))
    write_json(evidence / "denominator_checks.json", dict(utc=now(), n=len(records), membership_exact=True,
               partial_seal_precedes_gold=True, status_sums_exact=True, task_sums_exact=True,
               correct_not_above_extracted_ok=True, benchmark_n={b:sum(s["n"] for s in summaries if s["benchmark"]==b) for b in BENCHMARKS}))
    print(json.dumps(dict(summaries=summaries,deltas=deltas),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
