# GATE_H_FINAL_AUDIT 合并修订

Gate H · Executor `01a1c160-3229-77f2-8386-e70a2b9e271b` · Planning `01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。

## 交付

范围为 Phase11 与 Phase13，8 个完整批次、57 个配置、25,536 条唯一生成。Phase13 原128与共同426作为旧 prompt448 子集另列，共69行。101个配对，43个完整配置的19,264条原文缺口和 D3 pilot 的98条缺口均保留。Phase14 排除。

D4 修复后的18个 canonical 配置和历史配置映射沿用 r2。D9、D10、D14 取消未闭合 thinking 自动 U 的门槛。优先有效正式答题区，答题区无有效承诺时回看全文。后续撤回、冲突或重开未完成实质推理保持 U。

## 受影响集合与结果

完整复核 601 条。其中未闭合 516 条，D9 11、D10 501、D14 4。已闭合且原答题区未决 85 条，D9 1、D10 84。核验原生成 token 的闭合状态与原记录相符。112 条同规则匿名裁定核验原文后复用，三名子任务新审489条。整合复看23条初审有选择但后文重开未完成推导或选项评估的案例，并逐条记录保守 U 的证据。其余24,935条未进入复核且预测证据一致。

601条中41条从U变成明确选择，19正确、22错误，均来自D10。D10未闭合501条复核恢复16（8C、8W），原答题区未决且已闭合84条恢复25（11C、14W）。D9、D14分数不变。D10 Native C/W/U=168/69/211，K2 current_t λ=0.5 为196/90/162，K3 fixed_t0 λ=0.9 为193/84/171，N均448。按相同 Native 重算配对差为 +6.25、+5.58 pp。

历史汇总和既有 gold 关联曾经可见。本轮复核投影不包含 gold、配置、旧预测和旧正确性。全部新预测封存后，才重放原 Main448 shuffle 并关联既有 gold。主表统一 v1，旧区域适配独立附录。

## 证据

- [HTML](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r3/index.html) · [中文报告](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r3/REPORT.md) · [主表 CSV](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r3/summary.csv) · [全文复核与旧适配对照](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_all_final_choice_20261110/phase11_phase13_r3/thinking全文复核.md)
- [影响集合](affected_coverage.json) · [复核与证据](affected_predictions_sealed.jsonl) · [逐题变化](prediction_changes.jsonl) · [封存](seal.json) · [gold 关联](gold_join.json) · [独立复算](verification.json)

Repo `/Users/singularity/Desktop/tflt_digai/tflt`，分支 `loopscope`，HEAD `014cb577e387fde976bf9b649d066f3577686c9b`。原 tracked dirty 保留，`git diff --check`、基点祖先检查退出0。代码及证据位于 Gate H 初次实现目录和本 fresh 目录，用户侧新表位于 `phase11_phase13_r3`。原两版加了当前入口，旧表和封存保留。

在外层 workspace 依次执行本目录 `python3 prepare_review.py`、`python3 reconcile.py`、`python3 integrate.py seal`、`python3 integrate.py score`、`python3 verify_revision.py`、`python3 render.py`，以本目录文件的相对工作区路径传参，退出码均0。Python compile、HTML 69行及链接检查、Node JS语法检查均通过。仅本地CPU离线处理，未运行新推理、远程读取、GPU或云操作。提交规划验收。
