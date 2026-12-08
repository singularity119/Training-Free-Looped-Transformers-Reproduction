# Gate H 修订补件

Executor `01a1c160-3229-77f2-8386-e70a2b9e271b` · Planning `01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。

## 配置与范围

原配置解析以连字符切段，把 fixed-t0 和 current-t 误拆后落入 lag1 分支。改为完整 canonical ID 匹配，未知策略显式失败。D4 按原 manifest 对齐 18 个配置，分布为 Native 1、Loop 2、fixed_t0 6、current_t 6、lag1 3。同步校核 D/2048 18 个、D3 pilot 18 个、D5 两轮与 reference0 15 个、D6 12 个、D8 3 个。D4 的 54 个 S0/S1/S2 历史视图正确对齐本版配置。配置名在批次与 prompt 内无重复。

按用户最新范围仅 Phase11、Phase13。独立从原封存按批次/配置/题目去重得 8 批、57 个完整配置、25,536 条唯一原文。首轮128和共同426仍为从属视图，主表 69 行。逐字段核对 69 行分值与 101 对配对数据均沿用原值。Phase14 既有证据保留，修订版各表不纳入。D/2048、D5两轮、D6、D8 的缺口仍为43个完整配置和19,264条原文，D3 pilot 另缺98条。

## D10

对 1,344 条实际 token 序列复算生产者边界。生产者记录所有 prompt 有一个起始 token 151667。501 条生成 token 序列无 151668 闭合，生产者 final token 数为0。其中498条达到长度上限、3条EOS。旧生产者的 S2 使用 whole_generated_output，final_span 属诊断。Gate H 封存前主动把首闭合作为选择区域门槛，因此该501条被自动 U。此门槛比公开 v1 严格，D9、D10、D14 全部逐行标明适配。

旧 D13 有选择的 112 条由三名子任务匿名按全文口径复核。初审有24条判断为完成承诺，执行整合对8条重新检查、改口信号或未完假设保守保留U，最终16条有明确承诺、96条未决。仅看匿名原文、实际选项和截断信息。逐条裁定、支持区间和原子任务记录保留。诊断未关联 gold，原封存预测与评分保持。

请求规划在两项处置中判断。可以保留逐行标注的封存适配分。若要求去除无闭合硬门槛，需继续匿名复核 D10 其余389条及同一规则影响的 D9 11条、D14 4条，再另版封存和关联 gold。该112条诊断子集有选择偏差，未将其直接计成新主分。

## 工件与执行

- [修订版 HTML](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r2/index.html) · [中文报告](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r2/REPORT.md) · [主表 CSV](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r2/summary.csv)
- [D10 说明](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r2/D10边界复核.md) · [配置核对](configuration_verification_phase11_phase13.json) · [D10 生产者边界](producer_boundaries_501.jsonl) · [D10 匿名全文复核](d10_whole_output_diagnostic.jsonl)

在工作区运行本目录 `prepare_d10_review.py`、`close_d10_review.py`、`repair.py`、`render.py`，最终退出码均0。独立回读69行HTML、CSV范围、历史D4关联，检查HTML链接与JS语法，均退出0。仓库仍为 loopscope@014cb577，`git diff --check` 退出0。未重新关联 gold、未修改封存、未新增推理或远端操作。原报告入口加了修订链接，原结果文件保留。由规划决定验收。
