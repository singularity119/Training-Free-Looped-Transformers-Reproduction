# GATE_H_FINAL_AUDIT

Gate H · LoopScope Phase13 历史 GPQA Main 明确最终选择 v1。
Executor `01a1c160-3229-77f2-8386-e70a2b9e271b`，planning `01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。

## 结果

完成全部可访问的 9 个完整批次、60 个完整配置、26,880 条唯一原文。D4 18×448，D9/D10/D11/D12/D14 各 3×448，Phase13 旧 prompt 6×448、新 prompt 18×448，Phase14 三个训练终点 3×448。Phase13 原 128 和共同 426 是旧 prompt 448 的子集，增加 12 行展示。共 72 行 v1 结果，101 个同题配对。Phase14 三组使用同一个 Qwen3-4B-Instruct-2507 基座的不同训练终点，独立分组。

封存前已见历史汇总。三名子任务按匿名材料复核 D4 的 611 条及早期批次的 650 条，父线程复核 D14 和 Phase14 的 114 条。其余新提取按冻结规则得到 16,925 条安全终答、516 条结构性未决。Gate G 8,064 条可读原文、身份、选择和证据经核验后按原封存复用。统一封存后以原 448 题序回放选项 shuffle 并关联已有 gold。独立复算 N/C/W/U、72 行 ACC/未决界限、101 个配对及 8,064 条 Gate G 预测的直接一致性。

D10 有 501 条可验证的未闭合 thinking，整批 U=585。较旧 D13 提取，196 条由选项转为 U，其中 112 条是未闭合 thinking，84 条在答题区经盲审仍未决。D4 K3 fixed_t0 λ=0.9 为 253/448，相对同批普通 K3 Loop +5.13 pp。Phase13 新 prompt 的 K2 fixed_t0 λ=0.9 为 246/448，相对同批普通 K2 Loop +0.67 pp。这些是描述性点差。

## 原文缺口

43 个完整配置、19,264 条缺原文。D/2048 为 18×448，D5 repeat1/2 各 5×448，D6 为 12×448，D8 为 3×448。D3 pilot 另有 18 个不平衡配置、98 条已生成原文缺失。规划已收到缺口通报并确认无新增精确可访问归档。D2 同 D/2048 raw，D5 reference0 的五行指向 D4，D6 CoT Native 为 full/prefill 共用。

## 工件

- [中文报告](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/REPORT.md)
- [可筛选 HTML](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/index.html)
- [统一结果 CSV](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/summary.csv) · [全部覆盖](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/inventory.csv) · [缺失](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/missing.csv) · [配对](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/paired.csv) · [旧分附表](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/old_appendix.csv)
- [逐题分数与来源](scored_rows.jsonl) · [预测封存](prediction_seal.json) · [Gold 关联](gold_join.json) · [独立复算](verification.json) · [精确缺失指针](missing_source_pointers.jsonl)

## 执行证据

工作树起止均为 `/Users/singularity/Desktop/tflt_digai/tflt`，`loopscope@014cb577e387fde976bf9b649d066f3577686c9b`。基点祖先检查及 `git diff --check` 退出 0。原 206 条可见 dirty 项保留，未更改已跟踪文件。增量只在本 fresh 证据目录和外层同名报告目录。

设 `H=tflt/.planning/phase13/gpqa_all_final_choice_20261110/20261110_gate_h`，在外层 workspace 依次执行 `python3 "$H/fetch.py"`、`python3 "$H/fetch.py" phase14`、`python3 "$H/fetch.py" phase14-panels`、`python3 "$H/prepare.py" grid|early|ret|long|train`（逐项调用）、`python3 "$H/review_parent.py"`、`python3 "$H/score.py" seal`、`python3 "$H/score.py" score`、`python3 "$H/verify.py"`、`python3 "$H/report.py"`、`python3 "$H/missing_sources.py"`。最终各命令退出 0。Python compile 检查和 Node 模拟 DOM 的 HTML 筛选/排序行为验证退出 0。

前置修正包括 D14 manifest 相对路径，Phase14 正式记录层级与独立重渲染后的 panel，以及 CE/FROB 共用源 pool 的对象去重。失败尝试发生在最终封存和关联 gold 前（共用 pool 是最终 verifier 的重复 URI 校验修正）。OSS 只读，逐对象状态在 D14_fetch.jsonl、Phase14_fetch.jsonl 与 Phase14_panels_fetch.jsonl。GPU、外部模型、HPC/SSH/VPN、云提交和 push 均未使用。无新增显著性检验。

提交规划轻量验收，决策由规划作出（PASS / PASS_WITH_FIXES / BLOCK）。
