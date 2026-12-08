"""Render the one v1 result table and separate coverage and historical views."""
from collections import Counter
from html import escape
from itertools import groupby

from catalog import COMMON, I, OLD128, Q, T
from prepare import HERE, read
from score import OUT
from verify import csv_rows


def percent(x):
    return f"{100*float(x):.2f}%"


def delta(x):
    return f"{float(x):+.2f}" if x else "—"


def cells(r):
    return [r["configuration"], r["N"], r["C"], r["W"], r["U"], percent(r["ACC"]),
            f'{percent(r["lower"])}–{percent(r["upper"])}',
            delta(r["delta_native_pp"]), delta(r["delta_loop_pp"])]


def row(values, attr=""):
    return f"<tr{attr}>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>"


def headers(values):
    return "<thead><tr>" + "".join(f"<th scope=\"col\">{escape(str(v))}</th>" for v in values) + "</tr></thead>"


def subheading(r):
    fields = (r["prompt"], f'{r["max_new_tokens"]} tokens', r["platform"], r["decoding"],
              r.get("score_rule", ""))
    return " · ".join(filter(None, fields))


FIELDS = ["配置", "N", "C", "W", "U", "ACC", "未决界限", "Δ Native (pp)", "Δ 同 K Loop (pp)"]
RESULT_HEADING = "统一 v1 主表"
OVERVIEW = (
    "9 个完整批次、60 个配置、26,880 条唯一生成已统一到「明确最终选择 v1」。"
    "首轮 128 和共同 426 另列为旧 prompt 448 的子集，共 12 行，复用同一原文与预测。"
    "43 个完整配置缺 19,264 条原文，另有 D3 不平衡 pilot 的 18 个配置、98 条原文缺失。"
)
METRICS = (
    "C 为正确，W 为确定错误，U 为有原文但最终选择未决。ACC=C/N，U 保留在分母中。"
    "未决界限 [C/N,(C+U)/N] 仅反映 U 的极端取值。"
    "差值只在同一批次、同一题集内计算。表中「—」表示该差值无对应参考或该行本身就是参考。"
)
DETAILS = [
    "D4 的 K3 fixed_t0 λ=0.9 为 253/448（56.47%），相对普通 Loop K3 +5.13 pp。"
    "K2 current_t λ=0.5 为 249/448（55.58%），相对普通 Loop K2 +3.57 pp。",
    "Phase13 新 prompt 的 18 组直接复用核对过的 Gate G 预测。K2 fixed_t0 λ=0.9 的点估计最高，"
    "246/448（54.91%），相对同批普通 Loop K2 +0.67 pp。旧 prompt 448 的普通 Loop K2 为 250/448，"
    "K2 current_t λ=0.5 为 242/448，两者差 −1.79 pp。",
    "D10 Thinking-2507 8192 共有 585 条 U，其中 501 条没有闭合已由 prompt 打开的 thinking 区。"
    "相对旧 D13 提取，196 条由有选项转为 U，包含无 thinking 闭合的 112 条，以及复核中仍未完成或冲突的 84 条。"
    "D14 同型号、32768 预算的 3 组共有 4 条 U；Native 为 270/448（60.27%）。两批比较是描述性的。",
    "Phase14 的 CE、SP、FROB 各为 Qwen3-4B-Instruct-2507 基座的独立训练终点，使用专用 CoT prompt。"
    "按本版分别为 169/448、162/448、161/448。该面板没有匹配的 Native 或普通 Loop。",
]
PROTOCOL = [
    "同题事后重评分。执行线程在冻结规则和提取前已见历史汇总；新复核只看匿名编号、实际四个选项、完整输出及截断信息，"
    "按需要回读答题区和较早候选，不借助题目推导答案。",
    "新提取 18,816 条，含安全终答 16,925、结构性未决 516、逐条语义复核 1,375。"
    "另复用 Gate G 的 8,064 条（7,578 自动、486 语义复核），已核对原文、预测和证据区间。"
    "这次仍按已有 Gate G 预测使用原复核边界，规划对原 G 的接受状态未由本 Gate 推定。",
    "先封存所有可访问输出的预测，再关联已有 gold。全部与 GPQA Main448 的原身份和展示选项一致，"
    "在完整 448 题序上重放 shuffle seed 20261008，再取子集。"
    "独立复算 72 行和 101 个配对。配对 gain 指目标 C、参考 W/U，loss 指目标 W/U、参考 C。",
    "旧 2,633 条不平衡快照只作来源追溯。共同 426 按快照中六组都有原文选出，"
    "存在完成情况选择偏差。首轮 128 和共同 426 均包含于旧 prompt 448。",
    "D2 是 D/2048 的同输出 S1 视图。D5 reference0 的五配置复用 D4。D5 两个 repeat 的历史工件报告了 token 序列复现，"
    "本次缺少两轮原文，覆盖清单保留其各自配置。D6 的 CoT Native 供 full 与 prefill 比较共用。",
    "灵境基座模型均标为 UNVERIFIED_OSS_COPY；原版 Qwen3-4B 的 thinking 开关属运行设置。"
    "不同批次的 prompt、生成预算、平台和模型权重来源可能同时变化，跨批点差只作描述。本轮无显著性检验。",
]


def missing_groups(missing):
    result = []
    for batch, chunk in groupby(missing, key=lambda r: r["batch"]):
        members = list(chunk)
        source = members[0]["missing_source"]
        if batch == "D/2048":
            source = "D-2048-S0.json 的 closure.raw_roots 逐配置绑定全部 HPC 路径"
        result.append([batch, len(members), sum(int(x["expected_n"]) for x in members), source])
    return result


def report_markdown(summary, missing):
    lines = ["# GPQA Main 历史配置统一重评分", "", OVERVIEW, "", METRICS, ""]
    lines.extend(f"- {s}" for s in DETAILS)
    lines += ["", f"[筛选结果表]({OUT / 'index.html'}) · [主表 CSV]({OUT / 'summary.csv'}) · "
              f"[逐配置覆盖]({OUT / 'inventory.csv'}) · [配对 CSV]({OUT / 'paired.csv'}) · "
              f"[历史评分附表]({OUT / 'old_appendix.csv'})", "", f"## {RESULT_HEADING}", ""]
    for model in (I, Q, T):
        lines.extend([f"### {model}", ""])
        model_rows = (r for r in summary if r["model"] == model)
        for batch, records in groupby(model_rows, key=lambda r: r["batch"]):
            group = list(records)
            lines += [f"#### {batch}", "", f'{subheading(group[0])} · {group[0]["membership"]}', "",
                      "|" + "|".join(FIELDS) + "|", "|---|" + "---:|" * 8]
            lines.extend("|" + "|".join(cells(r)) + "|" for r in group)
            lines.append("")
    lines += ["## 原文缺失", "", "|批次|配置数|期望原文|待补来源|", "|---|---:|---:|---|"]
    for record in missing_groups(missing):
        lines.append("|" + "|".join(str(x) for x in record) + "|")
    lines += ["", f"每个配置及其入口见[缺失清单]({OUT / 'missing.csv'})。", "", "## 口径与证据", ""]
    lines.extend(f"- {s}" for s in PROTOCOL)
    lines += ["", f"[冻结规则]({HERE / 'RULES.md'}) · [预测封存]({HERE / 'prediction_seal.json'}) · "
              f"[逐题预测与 gold]({HERE / 'scored_rows.jsonl'}) · [逐题配对翻转]({HERE / 'pair_members.jsonl'}) · "
              f"[独立复算]({HERE / 'verification.json'})"]
    return "\n".join(lines) + "\n"


STYLE = """
:root{font:15px/1.55 system-ui,sans-serif;color:#19283a;background:#f5f7fa}
body{margin:0}main{max-width:1450px;margin:auto;padding:32px 24px 70px}
h1{font-size:clamp(26px,4vw,42px);margin:0 0 12px;color:#153453}h2{margin:32px 0 12px}
p,li{max-width:104ch}a{color:#175694}a:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #ffbf47}
.intro{padding:20px 24px;background:#e6effa;border-radius:14px}
.controls{display:flex;gap:15px;flex-wrap:wrap;align-items:flex-end;margin:20px 0 10px}
label{display:grid;gap:4px;font-weight:650}select,input{font:inherit;padding:7px 9px;border:1px solid #8499b1;border-radius:6px;background:white;color:#19283a}
.scroll{overflow:auto;border:1px solid #d0d9e3;border-radius:10px;background:white}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 10px;text-align:left;border-bottom:1px solid #e4e9f1;vertical-align:top}
th{background:#e9eff6;color:#153453;white-space:nowrap}
tr:nth-child(even){background:#f9fbfd}.secondary{color:#46596d;font-size:.92em}
#results td:nth-child(n+5){text-align:right;white-space:nowrap}
#results td:nth-child(1){font-size:.9em}#results td:nth-child(2){min-width:160px}
details{margin-top:20px}summary{font-size:1.18rem;font-weight:650;cursor:pointer}
small{display:block;color:#46596d}li{margin:6px 0}
"""
JS = """
const controls = ["model", "batch", "search", "order"].map(id => document.getElementById(id));
const tbody = document.querySelector("#results tbody");
const records = Array.from(tbody.rows);
function refresh() {
  const [model, batch, query, order] = controls.map(x => x.value);
  const q = query.trim().toLocaleLowerCase();
  const visible = records.filter(row =>
    (!model || row.dataset.model === model) &&
    (!batch || row.dataset.batch === batch) &&
    (!q || row.textContent.toLocaleLowerCase().includes(q)));
  if (order !== "default") {
    const key = order === "accuracy" ? "acc" : "u";
    visible.sort((a,b) => Number(b.dataset[key]) - Number(a.dataset[key]));
  }
  tbody.replaceChildren(...visible);
  document.getElementById("counter").textContent = "显示 " + visible.length + " / " + records.length + " 行";
}
controls.forEach(x => x.addEventListener(x.tagName === "INPUT" ? "input" : "change", refresh));
refresh();
"""


def options(values):
    return '<option value="">全部</option>' + "".join(f"<option>{escape(s)}</option>" for s in values)


def report_html(summary, missing, old):
    display = sorted(summary, key=lambda x: (I, Q, T).index(x["model"]))
    tr = [
        row([r["model"], r["batch"], subheading(r), r["membership"], *cells(r)],
            f' data-model="{escape(r["model"])}" data-batch="{escape(r["batch"])}"'
            f' data-acc="{r["ACC"]}" data-u="{r["U"]}"') for r in display
    ]
    missing_rows = [row(r) for r in missing_groups(missing)]
    old_columns = ["批次", "历史配置", "旧口径", "N", "旧 C", "旧 ACC", "本表 C", "本表 − 旧 (pp)"]
    revised_rules = "v1_rule" in old[0]
    if revised_rules:
        old_columns.append("本表口径")
    old_rows = [row([r["batch"], r["configuration"], r["old_rule"], r["N"], r["old_C"],
                     percent(r["old_ACC"]), r["v1_C"] or "—", delta(r["delta_v1_minus_old_pp"]),
                     *([r["v1_rule"]] if revised_rules else [])])
                for r in old]
    bullets = lambda xs: "".join(f"<li>{escape(x)}</li>" for x in xs)
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPQA Main 历史配置统一重评分</title><style>{STYLE}</style>
<main>
<section class="intro"><h1>GPQA Main 历史配置统一重评分</h1><p>{OVERVIEW}</p>
<p>{METRICS}</p><small>2026-11-10 · LoopScope Gate H · 规划验收待确认</small></section>
<h2>{RESULT_HEADING}</h2>
<div class="controls">
<label>模型<select id="model">{options((I, Q, T))}</select></label>
<label>批次<select id="batch">{options(dict.fromkeys(r["batch"] for r in summary))}</select></label>
<label>筛选关键词<input id="search" type="search" placeholder="例如 fixed_t0、K3、A100"></label>
<label>排序<select id="order"><option value="default">模型与批次</option>
<option value="accuracy">ACC 从高到低</option><option value="unresolved">U 从多到少</option></select></label>
</div>
<p id="counter" aria-live="polite" class="secondary">显示 {len(summary)} 行</p>
<p><a href="summary.csv">主表 CSV</a> · <a href="paired.csv">配对 CSV</a> ·
<a href="inventory.csv">全部配置覆盖</a> · <a href="REPORT.md">中文报告</a></p>
<div class="scroll"><table id="results">
{headers(["模型", "批次", "Prompt、预算与平台", "样本归属", *FIELDS])}<tbody>{"".join(tr)}</tbody>
</table></div>
<h2>批次内结果</h2><ul>{bullets(DETAILS)}</ul>
<h2>原文缺失</h2><p><a href="missing.csv">逐配置缺失清单 CSV</a></p>
<div class="scroll"><table>{headers(["批次", "配置数", "期望原文", "待补来源"])}
<tbody>{"".join(missing_rows)}</tbody></table></div>
<details><summary>历史评分附表</summary><p>同一输出可有多个历史评分视图。<a href="old_appendix.csv">附表 CSV</a></p>
<div class="scroll"><table>{headers(old_columns)}
<tbody>{"".join(old_rows)}</tbody></table></div></details>
<details><summary>提取、封存与配对口径</summary><ul>{bullets(PROTOCOL)}</ul></details>
</main><script>{JS}</script></html>
"""


if __name__ == "__main__":
    summary = csv_rows(OUT / "summary.csv")
    missing = csv_rows(OUT / "missing.csv")
    old = csv_rows(OUT / "old_appendix.csv")
    check = read(HERE / "verification.json")
    assert len(summary) == check["config_views"] and len(missing) == 61
    for name, text in (("REPORT.md", report_markdown(summary, missing)),
                       ("index.html", report_html(summary, missing, old))):
        with (OUT / name).open("x") as stream:
            stream.write(text)
