"""Render the single whole-text v1 result table and an adaptation appendix."""
from collections import Counter
from html import escape

from integrate import HERE, OUT
from prepare import read
import report
from verify import csv_rows


BOUNDARY_FILE = "thinking全文复核.md"
APPENDIX = "thinking_region_adaptation.csv"


def current_counts(row, prefix):
    return "/".join(row[f"{prefix}_{x}"] for x in "CWU")


def format_coverage(groups, changes):
    n = {(x["batch"], x["classification"]): x["n"] for x in groups}
    edits = Counter()
    for item in changes:
        edits[item["batch"], item["boundary"], item["outcome"]] += item["n"]
    return [
        [b, title, str(n[b, k]), str(edits[b, k, "C"]), str(edits[b, k, "W"]),
         str(n[b, k] - edits[b, k, "C"] - edits[b, k, "W"])]
        for (b, k), title in (
            (("D9", "unclosed"), "未闭合"),
            (("D9", "closed_prior_U"), "已闭合且答题区未决"),
            (("D10", "unclosed"), "未闭合"),
            (("D10", "closed_prior_U"), "已闭合且答题区未决"),
            (("D14", "unclosed"), "未闭合"),
        )
    ]


def md_table(headers, rows):
    return "\n".join([
        "|" + "|".join(headers) + "|",
        "|" + "|".join("---" for _ in headers) + "|",
        *("|" + "|".join(x) + "|" for x in rows),
    ])


def audit_appendix(coverage, legacy):
    affected = md_table(["批次", "原边界", "复核数", "U→C", "U→W", "仍为 U"], coverage)
    compared = md_table(
        ["批次", "配置", "旧适配 C/W/U", "全文 v1 C/W/U", "变化 (pp)"],
        [[r["batch"], r["configuration"], current_counts(r, "adapted"),
          current_counts(r, "v1"), report.delta(r["delta_pp"])] for r in legacy],
    )
    return f"""# Thinking 全文承诺复核及旧区域适配附录

公开 v1 允许从完整生成中识别最后完成且未撤回的明确承诺。有清楚的正式答题区承诺时优先使用。答题区无有效承诺时回看全文，同时检查后续撤回、冲突和未完成的实质性再推理。

复核全部 516 条未闭合，以及 85 条已闭合但原答题区未决的记录。其中 112 条复用同一全文规则下已经封存的匿名裁定，489 条重新匿名复核。分组由生成 token 和原答题区未决状态决定。整合时对 23 条初审选择改判 U，依据是后文重新展开且未完成的实质推导或选项评估。仅重述题意、已确定的选项或排版的片段可以保留先前完整承诺。

{affected}

初版区域适配把未闭合输出一律计 U，并限制在首闭合后的答题区识别。下表保留其分数作为历史对照，主表使用全文 v1。所有 U 保留在 N=448 分母中。

{compared}

[旧区域适配附表 CSV]({OUT / APPENDIX}) · [全部 601 条裁定]({HERE / 'affected_predictions_sealed.jsonl'}) · [逐题评分变化与原文依据]({HERE / 'prediction_changes.jsonl'}) · [无 gold 封存]({HERE / 'seal.json'}) · [gold 关联]({HERE / 'gold_join.json'})
"""


def main():
    summary = csv_rows(OUT / "summary.csv")
    missing = csv_rows(OUT / "missing.csv")
    old = csv_rows(OUT / "old_appendix.csv")
    legacy = csv_rows(OUT / APPENDIX)
    checked = read(HERE / "verification.json")
    coverage = format_coverage(read(HERE / "affected_coverage.json")["groups"], checked["changes"])
    corrected = sum(int(x[3]) for x in coverage)
    wrong = sum(int(x[4]) for x in coverage)
    still_u = sum(int(x[5]) for x in coverage)
    assert corrected + wrong == checked["changed"] and corrected + wrong + still_u == 601
    report.OUT = OUT
    report.RESULT_HEADING = "明确最终选择 v1 主表"
    report.OVERVIEW = (
        "范围为 Phase11 和 Phase13。8 个完整批次、57 个配置、25,536 条唯一生成。"
        "首轮 128 和共同 426 是旧 prompt 448 的子集，另列 12 行。"
        "43 个完整配置缺 19,264 条原文，D3 不平衡 pilot 的 18 个配置另缺 98 条。"
    )
    report.DETAILS = [
        report.DETAILS[0], report.DETAILS[1],
        f"D9、D10、D14 共复核 601 条受旧 thinking 区域门槛影响的输出。"
        f"{corrected+wrong} 条从未决恢复为明确选择，其中 {corrected} 条正确、{wrong} 条错误，"
        f"{still_u} 条仍未决。旧区域适配分保留在独立附录。",
    ]
    report.PROTOCOL = [
        "同题事后重评分。执行线程此前已见历史汇总和既有 gold 关联。新复核材料只含匿名编号、实际选项、全文和截断信息。",
        "有完成的正式答题区承诺时优先使用。答题区未决时回看全文；缺少 thinking 闭合本身不触发 U。"
        "D9、D10、D14 的 516 条未闭合与 85 条已闭合但答题区未决输出均复核，含复用 112 条匿名裁定、新审 489 条。",
        "本版修订预测全部封存后关联已有 gold，仍使用完整 Main448 原题序回放选项 shuffle seed 20261008。"
        "独立复算 69 行和 101 个同题配对；配对 gain 指目标 C、参考 W/U，loss 指目标 W/U、参考 C。",
        *report.PROTOCOL[4:],
    ]
    md = report.report_markdown(summary, missing).split("## 口径与证据")[0]
    md += "## 口径与证据\n\n" + "\n".join(f"- {item}" for item in report.PROTOCOL) + "\n\n"
    md += (f"[本版规则]({HERE / 'RULES.md'}) · [预测封存]({HERE / 'seal.json'}) · "
           f"[逐题评分]({HERE / 'scored_rows.jsonl'}) · [配对翻转]({HERE / 'pair_members.jsonl'}) · "
           f"[独立复算]({HERE / 'verification.json'}) · [全文复核与旧区域适配附录]({OUT / BOUNDARY_FILE})\n")
    coverage_table = report.headers(["批次", "原边界", "复核数", "U→C", "U→W", "仍为 U"])
    coverage_rows = "".join(report.row(r) for r in coverage)
    adaptation_block = (
        f'<details><summary>Thinking 全文复核与旧区域适配附录</summary>'
        f'<p><a href="{escape(BOUNDARY_FILE)}">复核依据与逐批对照</a> · '
        f'<a href="{APPENDIX}">旧区域适配 CSV</a></p>'
        f'<div class="scroll"><table>{coverage_table}<tbody>{coverage_rows}</tbody></table></div></details>'
    )
    html = report.report_html(summary, missing, old).replace("</main>", adaptation_block + "</main>")
    for name, body in (("REPORT.md", md), ("index.html", html), (BOUNDARY_FILE, audit_appendix(coverage, legacy))):
        with (OUT / name).open("x") as f:
            f.write(body)


if __name__ == "__main__":
    main()
