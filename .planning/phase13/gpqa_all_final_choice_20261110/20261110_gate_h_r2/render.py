"""Render the revised, scope-limited report from corrected CSVs and blind evidence."""
from pathlib import Path
import sys

R2 = Path(__file__).resolve().parent
FIRST = R2.parent / "20261110_gate_h"
sys.path.insert(0, str(FIRST))
from prepare import read
import report
from verify import csv_rows
from repair import OUT


REVIEW_NAME = "D10边界复核.md"
EXPLANATION = (
    "D9、D10、D14 按 Gate H 在封存前固定的 thinking 区域适配计分。"
    "首次可信闭合后的区域用于选择识别，确认从未闭合时自动 U。"
    "公开的「明确最终选择 v1」没有要求把未闭合 thinking 一律判 U。"
    "这些行保留封存结果并逐行标注适配口径，适配分和全文 v1 分须分别解读。"
)


def review_page(n, evidence):
    assert n["review_count"] == evidence["old_selected_no_close"] == 112
    assert n["completed"] == 16 and n["unresolved"] == 96 and not n["gold_joined"]
    return f"""# D10 thinking 边界复核

{EXPLANATION}

## 生产者证据

D10 的 1,344 条记录均由原生产者记录 prompt 中一个 thinking 起始 token，ID 为 151667。回读实际生成 token 序列并独立核对 thinking 闭合 token（151668），501 条生成序列没有闭合 token，生产者记录的 final token 数也为 0。分布为 Native 201，K2 current_t λ=0.5 为 144，K3 fixed_t0 λ=0.9 为 156。498 条达到 8192 token 上限，3 条以 EOS 结束。

原生产者仍用 whole_generated_output 做 S2 评分，final_span 记录的边界仅用于诊断。Gate H 初次冻结主动把该结构边界用作答题区约束，所以 501 条 U 由区域门槛触发，独立于每条正文是否作出承诺。

[生产者实现]({FIRST.parents[3] / 'src/tflt/loopscope/phase11_thinking2507.py:97'}) · [逐条 token 边界]({R2 / 'producer_boundaries_501.jsonl'}) · [计数核对]({R2 / 'producer_boundary_check.json'})

## 112 条匿名全文复核

选择范围为 501 条中的旧 D13 有选择记录。复核者只见匿名 ID、实际选项、全文和截断标志。首轮有 24 条被判为有承诺。执行整合复看其中有复查、改口信号或未完成假设的边界案例，保守将 8 条保留为 U。最终 {n["completed"]} 条可识别明确承诺，{n["unresolved"]} 条未决。复核依据包括后续是否重新检查答案、承诺是否完成、选项文字能否唯一映射。

例如，check-067 以明确的 B 和匹配的数量结束。check-003 完整列出四个可行系统并排除第五个，唯一匹配数量 4。check-025 虽然先选 D，后来又检查多个实际选项并在列表中截断。

该子集的选取依赖旧提取状态，16/112 不能外推到其余 389 条或整个 D10。本次复核未关联 gold，只保存承诺与证据区间。三组 D10 的封存主表保持原值。

[逐条匿名裁定]({R2 / 'd10_whole_output_diagnostic.jsonl'}) · [复核计数]({R2 / 'd10_review_summary.json'})

## 规划可选处置

- 保留已封存的适配结果，沿本报告逐行标注适配规则及全文复核差异。
- 如果主表须采用无闭合硬门槛的全文 v1，按同一匿名规则复核 D10 其余 389 条。D9 和 D14 分别还有 11 条和 4 条同类未闭合输出，跨批统一时同批纳入。先另版封存，再关联 gold，保留本轮适配分作为历史视图。
"""


def main():
    summary = csv_rows(OUT / "summary.csv")
    inv = csv_rows(OUT / "missing.csv")
    old = csv_rows(OUT / "old_appendix.csv")
    check = read(R2 / "configuration_verification_phase11_phase13.json")
    review = read(R2 / "d10_review_summary.json")
    producer = read(R2 / "producer_boundary_check.json")
    assert len(summary) == check["score_rows_equal"] == 69
    report.OUT = OUT
    report.RESULT_HEADING = "v1 结果与已封存的 thinking 区域适配"
    report.OVERVIEW = (
        "范围为 Phase11 和 Phase13。8 个完整批次、57 个配置、25,536 条唯一生成。"
        "首轮 128 和共同 426 是旧 prompt 448 的子集，另列 12 行。"
        "43 个完整配置缺 19,264 条原文，D3 不平衡 pilot 的 18 个配置另缺 98 条。"
    )
    report.DETAILS = [
        report.DETAILS[0], report.DETAILS[1],
        EXPLANATION + " D10 501 条未闭合。对其中旧 D13 有选择的 112 条做全文盲审，"
        "16 条可识别明确承诺、96 条未决。本次没有给该诊断子集计分。",
    ]
    report.PROTOCOL[1] = (
        "在本次范围内，新提取 17,472 条，含安全终答 15,663、适配规则下的结构性未决 516、"
        "逐条语义复核 1,293。另复用 Gate G 的 8,064 条。"
    )
    report.PROTOCOL[3] = (
        "修订版重新核对 69 行结果和 101 个配对，原预测与计分保持。"
        "D4 18 个配置按原 manifest 纠正命名，其他历史配置与附表按相同映射检查。"
        "配对 gain 指目标 C、参考 W/U，loss 指目标 W/U、参考 C。"
    )
    extra = (f"\n[D10 边界与匿名全文复核]({OUT / REVIEW_NAME}) · "
             f"[修订版配置与计分核对]({R2 / 'configuration_verification_phase11_phase13.json'})\n")
    md = report.report_markdown(summary, inv) + extra
    html = report.report_html(summary, inv, old).replace(
        "<h2>原文缺失</h2>", f'<p><a href="{REVIEW_NAME}">D10 边界与匿名全文复核</a></p><h2>原文缺失</h2>',
    )
    for name, content in (("REPORT.md", md), ("index.html", html), (REVIEW_NAME, review_page(review, producer))):
        with (OUT / name).open("x") as stream:
            stream.write(content)


if __name__ == "__main__":
    main()
