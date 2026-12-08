# 四套冻结推理输入

本轮从历史正式任务回读的已渲染 panel 导出 2,163 条输入。每个配置使用同一组四个文件，按物理 JSONL 行顺序读取。全量按历史 tokenizer 重新编码，2,163 条均与保存的 input_ids 逐元素一致。

| 行内 bench | 文件 | 题数 | prompt token 范围 | 历史来源（相对 .planning/phase13） |
|---|---|---:|---:|---|
| GPQA | inputs/gpqa_main.jsonl | 448 | 89–2,819 | gpqa_retest_20261104/full/20261104T094719Z_r3/terminal_readback/output/inputs/panel.jsonl |
| MMLU-Pro | inputs/mmlupro.jsonl | 1,203 | 866–2,615 | mmlupro10_20261110/formal1_20261110024825/readback/output/node-0/panel.jsonl |
| LogiQA | inputs/logiqa2.jsonl | 256 | 97–393 | logiqa_bbh18_20261110/formal1_20261110150825/readback/output/node-0/panel.jsonl |
| BBH | inputs/bbh.jsonl | 256 | 511–879 | 同上，从原文件按 benchmark=bbh 过滤，保持相对顺序 |

bench_index 为各题单从 0 起的连续行号。identity 与 source_index 保留历史值，后者对 MMLU-Pro 并不连续，LogiQA 与 BBH 使用历史 Gate J 的联合 panel 编号。GPQA 历史题单仅有 identity，本轮 question_id 与之相同。SFA 题级种子和跨配置配对使用 bench 与 identity。四项 BBH 各 64 题，原 task 分别为 logical_deduction_five_objects、tracking_shuffled_objects_five_objects、boolean_expressions、date_understanding。

采用白名单复制历史输入元数据，包括原 user_message、prompt、input_ids、显示选项及题目合法答案域。MMLU-Pro 继承冻结的 5-shot 演示。GPQA 使用 11 月 4 日新版 gpqa_lmeval_final_v1。LogiQA/BBH 继承 Gate C 渲染文本与 token ID。已逐题对照评分侧 gold-free Native 输入索引，2,163/2,163 的 bench/identity、source_index、选项顺序及答案域一致。MMLU-Pro 的 node-0 与 node-1 历史渲染 panel 字节一致。LogiQA/BBH 的首次正式包、node-0 回读及最后 repair5 的 node-0 回读字节一致。

## 历史生产入口和 tokenizer

三个历史包均使用同一模型来源 `existing_phase13_oss`，挂载路径 `/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507`。模型和 tokenizer revision 在历史 manifest 中标为 `UNVERIFIED_OSS_COPY`。模型 RNG 的历史种子为 20261104，本轮独立 SFA 起点的全局种子为 20261118。

- GPQA 使用对应成功尝试的 `package/bootstrap.py` 启动 `package/runtime/scripts/loopscope/phase13_gpqa_retest_start.py`，再启动同目录 `phase13_gpqa_retest_worker.py`。包内 `runtime/src/tflt/loopscope/phase13_gpqa_retest.py:prepare_row` 将冻结模板和四个原始选项填入单条 user 消息，使用模型 tokenizer 的 `apply_chat_template(..., add_generation_prompt=True)`，同时核对文本编码与模板直接输出的 token 序列。
- MMLU-Pro 的 `formal1_20261110024825/package/bootstrap.py` 启动包内 `runtime/scripts/loopscope/phase13_mmlupro_start.py`，为 5-shot user_message 应用同一聊天模板。其 worker 为同目录 `phase13_mmlupro_worker.py`。
- LogiQA/BBH 的 `formal1_20261110150825/package/bootstrap.py` 启动该包自己的 `runtime/scripts/loopscope/phase13_mmlupro_start.py`。此版本直接校验 Gate C 已保存的 prompt 与 input_ids；worker 同名，但带有 Gate J 的 answer_spec 元数据适配。
- 三者均逐行运行 `tokenizer.encode(row["prompt"], add_special_tokens=False) == row["input_ids"]`，并用历史 input_ids 构造 batch=1 的 long tensor，attention_mask 全 1。核对特殊 token 及最后有效位置还需沿用历史 runtime 对这些原始 ID 的解释。重复套用模板、重排选项或重新采样会改变可比性。
- 三者生成后均先核对生成序列的 prompt 前缀，截取生成部分，保留 `generated_token_ids`、`raw_completion`（skip_special_tokens=True）和 `generated_text_with_special_tokens`（False）。本轮打包需要保留这三项供 MMLU-Pro 2048-token 截取与回读核验。

## 复现输入生成与核验

从工作区 `/Users/singularity/Desktop/tflt_digai` 运行下列命令。脚本会对相同的现有输出执行逐字节比较。

```sh
资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python \
  tflt/.planning/phase13/sfa_round1_20261118/code/build_inputs.py \
  --tokenizer-json 资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json
```

这项本地核验使用已留存 tokenizer.json。云端实际加载的模型与 tokenizer、实际执行的 SFA 运行时及新生成输出由本轮预检和正式回读分别提供证据。
