"""Report sealed/scored Phase12 v2 beside preserved strict v1."""
import argparse
import json
from pathlib import Path

from phase12_v2_score import LABELS, CELLS, BENCHMARKS, write_json


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]+
                      ["| "+" | ".join(map(str,row))+" |" for row in rows])


def report(root,evidence):
    root,evidence=Path(root),Path(evidence)
    summary=json.loads((root/"summary_v2.json").read_text())
    seal=summary["seal"]
    access=json.loads((evidence/"gold_access_started.json").read_text())
    complete=json.loads((evidence/"scoring_complete.json").read_text())
    assert seal["sealed_utc"]<access["utc"]<=complete["utc"] and seal["review_pending"]==0
    configs=summary["configs"];pairs=summary["paired_descriptive"];tasks=summary["bbh_tasks"]
    assert sum(c["n"] for c in configs)==16123
    for c in configs:
        assert sum(c["statuses"].values())==sum(c["verification"].values())==c["n"]
        assert c["v2_correct"]-c["v1_correct"]==c["v1_wrong_v2_right"]-c["v1_right_v2_wrong"]
        if c["benchmark"]=="math500":assert c["v1_correct"]==c["v2_correct"]
    lines=["# Phase12 Gate E：v2 明确最终承诺评分与严格 v1 对照", "",
           "**PARTIAL_INTERIM；用户在看到 v1 中途结果后要求的评分修订。** v2 对齐 Phase11 D13 final-choice-v1.0 的明确最终承诺语义，适配各任务的原生答案类型。它不是此前的 whole-output S2，也不是前瞻冻结的评分口径。分数恢复反映同一原始回答被新评分协议识别，不能称为模型能力提升。", "",
           "固定集合仍为 c1 已保存的 16,123 条：LogiQA 五组各 1,572，MATH 五组各 500；BBH 各组实际 N 不同且仅含部分套件。原始生成、候选、提示、8192 预算与运行安排均未改变；没有读取 c2 新 outcome 或给 C 发送成绩。", "",
           "## v2 规则与隔离", "",
           "LogiQA/BBH 选择题接受合法域内明确裸字母、括号、Markdown、boxed 和唯一明确自然语言选择；不要求指定 Answer 格式。推理内字母、排除、条件或未落实的猜测不作答案。明确撤回后的更正有效，未解决冲突、标号与附文矛盾保留为歧义。BBH 非选择题保持原生 literal/整数/括号/词序列等类型与次序，只放宽最终承诺的呈现形式。MATH 的 final-box、MathVerify0.9.0、依赖与超时规则不变，2,500 条原样复用 v1。", "",
           "新审阅视图随机匿名排序，只含匿名 id、完整模型 output、必要无 GT 选项和原生类型；已去掉 cell/config/canonical index、gold、旧提取和旧正确性。join 单独保存。对全部 13,623 条适用原文统一执行格式安全规则；复杂案例实际读取完整原文审阅，逐条保留 typed 选择/null、精确字符跨度、原因、方法和审阅者。", "",
           "新提取全部封存后才关联 gold。封存与首次 gold 访问时间以机器证据为准；历史 v1 暴露如实披露。完整提取数 "+str(seal["n"])+"，REVIEW_PENDING=0；方法计数：`"+json.dumps(seal["methods"],ensure_ascii=False)+"`。", ""]
    for benchmark,title in [("logiqa2","LogiQA 2.0：五组完整"),("math500","MATH-500：五组完整，评分未变"),("bbh","BBH：仅已保存子集 micro")]:
        rows=[c for c in configs if c["benchmark"]==benchmark]
        lines += ["## "+title,"",table(["组别","实际 N","v1正确数 / acc","v2正确数 / acc","净评分恢复 pp","旧错→新对 / 旧对→新错","v2明确提取数"],
           [[c["cell"],c["n"],f"{c['v1_correct']} / {c['v1_accuracy_pct']:.4f}%",f"{c['v2_correct']} / {c['v2_accuracy_pct']:.4f}%",
             f"{c['net_scoring_recovery_pp']:+.4f}",f"{c['v1_wrong_v2_right']} / {c['v1_right_v2_wrong']}",c["v2_clear"]] for c in rows]),""]
        if benchmark=="bbh":
            lines += ["BBH 以上分母不同，不能将各自 accuracy 直接相减当成方法收益。这不是 6,511 题完整 BBH，也不是 27 任务等权 macro；没有将缺失题记错或以缩小套件 macro 代替。",""]
    lines += ["## 四项固定比较：共同 identity 上的描述性差值", "",
              "LogiQA/MATH 为完整面板，BBH 只用各比较共同 identity。中断保存子集不等于随机抽样，不能外推全 BBH。本次未计算 CI、p 值、12 项 Holm 或最终显著性，未挑选 best 候选。", "",
              table(["benchmark","比较","交集 N","左/右正确数","delta pp","错→对 / 对→错"],
                    [[p["benchmark"],p["contrast"],p["intersection_n"],f"{p['left_correct']}/{p['right_correct']}",f"{p['delta_pp']:+.4f}",f"{p['wrong_to_right']}/{p['right_to_wrong']}"] for p in pairs]),"",
              "## BBH 原生任务覆盖与正确数", "",
              "每格为 v2 正确数/实际 N；0/0 为零覆盖，不是准确率 0。", "",
              table(["task","全量 N"]+[LABELS[c] for c in CELLS],
                    [[task,next(t["full_n"] for t in tasks if t["task"]==task)]+
                     [f"{next(t['v2_correct'] for t in tasks if t['task']==task and t['cell']==LABELS[c])}/{next(t['n'] for t in tasks if t['task']==task and t['cell']==LABELS[c])}" for c in CELLS]
                     for task in sorted({t["task"] for t in tasks})]),"",
              "## 全部分状态", "",
              table(["benchmark","组别","提取状态计数","验证状态计数"],[[c["benchmark"],c["cell"],json.dumps(c["statuses"],ensure_ascii=False),json.dumps(c["verification"],ensure_ascii=False)] for c in configs]),"",
              "所有格式失败、无承诺、歧义、解析失败和截断仍留在原分母。有明确最终承诺的截断回答依同一规则评分；未完成推理不由审阅者补答案。生成 token 长度、EOS/截断与原始耗时不因重评分改变，详见保留的 v1 报告对应表及逐题记录。", "",
              "## 可复核工件与限制", "",
              "`blind/all.jsonl` 为新匿名视图，`review/` 保存格式规则/实际审阅与证据，`sealed/final_decisions.jsonl` 与 `sealed/extraction_seal.json` 为 gold 前完成的唯一提取；`per_question_scores_v2.jsonl` 含逐题 v1/v2、原文和审阅依据。`accuracy_v1_v2.csv`、`paired_descriptive_v2.csv`、`bbh_task_coverage_v2.csv` 和 `per_question_v1_v2.csv` 为结果表。", "",
              "机器证据：`"+str(evidence.resolve())+"`。v1 完整结果保留于 `../gate_e_c1_partial_20261027T0215Z/REPORT.md`，未覆盖。模型来源仍为 UNVERIFIED_OSS_COPY；原生重复、反标签及题面缺陷保留，未删题或修标签。没有新推理、训练、GPU/HPC/浏览器操作、调度或 monitor 变更。Gate E v2 交付不代表 C、D 或阶段完成。", ""]
    with (root/"REPORT_V2.md").open("x") as f:f.write("\n".join(lines))
    write_json(evidence/"denominator_checks.json",dict(n=16123,reviewed_nonmath=13623,math_unchanged=2500,
               review_pending=0,status_sums_exact=True,recovery_deltas_exact=True,seal_precedes_gold=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("--root",required=True);p.add_argument("--evidence",required=True)
    a=p.parse_args();report(a.root,a.evidence)
