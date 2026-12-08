# SFA首轮评分入口（2026-11-18）

当前职责：仅新输出解析/评分，不提交、采集、重推或更改历史结果。`expected_cells.json`固定64格、34608条。新输出尚未交付时只能报告准备状态，不能报告评分完成。

## 固定协议

- GPQA：448题×16，8192上限原输出，精确末行答案v1。
- MMLU-Pro：1203题×16，原8192轨迹的前2048生成token，精确末行答案v1；未超限保持原raw_completion。对应tokenizer完整解码必须与保存全文一致。
- LogiQA：256题×16，8192原输出，语义最终选择v1。
- BBH：四任务各64、共256题×16，8192原输出，语义最终选择v1；整体等权macro在此等量面板上等于micro。
- 语义提取保守自动筛选沿用Gate J候选检测；所有截断/不确定转匿名复核，不能把未复核记录直接当U。审阅不得解题，不读取新gold或新correctness。语义自动筛选中的可疑上下文需复核。完成全部预测封存后才关联gold。
- 历史Native、LoopK2及同policy同λ SVD逐题对齐；current_t λ=.5为C2；λ=1的同强度SVD为NA。新m1↔m2及同m/λ的策略比较保留同题配对；策略差包含t0干预有无。

## 输入接入合同

采集方完整回读后提供规范化`canonical_index.jsonl`，每条字段：

`bench`（GPQA/MMLU-Pro/LogiQA/BBH）、`policy`（fixed_t0/current_t）、`m`（1/2）、`lambda`（0.1/0.5/0.9/1.0）、`identity`、绝对`raw_path`。

该索引是现有回读的字段映射，不重写raw。实际SFA producer schema与配置字段须在回读后对照采集manifest接入；不得凭目录名猜policy/m/lambda。接入时还需读取采集验证包确认K2、15–18、sfa_power、种子、fit/use、有效位置与异常计数。准备脚本直接逐条对照历史Native的prompt、input_token_ids、选项及答案域，并校验生成token数/全文解码。计时仅接受实测字段及其单位/设备/方法说明；缺失标NA，不能以总时间倒推方向拟合时间。

## 执行入口

使用已安装tokenizers的解释器：`资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python`，从项目根运行。

1. `prepare_blind.py --index <完整规范化索引> --native-inputs scoring/history_audit/native_inputs.jsonl --output <新prepared目录>`：完整64格、逐题身份和token核对；输出private、automatic、blind_review及timing_evidence，均不读gold。
2. 为每条blind_review形成`reviews.jsonl`：`id,prediction,evidence,reason`；prediction为合法标签或null，evidence必须为输出原文片段。仅向复核者提供匿名blind_review，不提供private、配置或gold。
3. `seal_predictions.py --prepared <prepared目录> --reviews <reviews.jsonl> --output <新sealed目录>`：检查全部复核完成后封存34608条。无摘要/digest。
4. `score_sealed.py --predictions <sealed/predictions.jsonl> --history scoring/history_audit/history_predictions.jsonl --gold <封存后才准备的gold.jsonl> --output <资产/报告/phase13/sfa_round1_20261118/新结果子目录>`：gold接口为`bench,identity,gold`；关联后输出64格C/W/U/N、ACC及配对比较。gold转换适配在全部预测封存后才实际执行。

输出目录使用新路径，不覆盖历史成绩或前次失败证据。首次完整回读的接入与计时字段映射仍须实际验证；脚本准备/合成检查不等于真实运行或科学Gate验收。

## 当前历史证据

见`history_audit/`。历史预测只导出prediction/outcome，不复制gold。历史outcome已见，不应把本轮称为完全未见历史结果的独立盲实验；新输出仍遵循提取与gold关联隔离。

完整回读由采集线程交付后再恢复本线程评分。此准备不创建第二个云任务监控器。
