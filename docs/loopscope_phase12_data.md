# Phase 12 数据消费 runbook

本文件只说明 Gate A 已准备的固定文本数据。Gate B/C 计算必须另外满足当前 control/handoff。

## 已发布资产

公共父 URI：

```text
oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/
```

推理 worker **只拉 `inference/`**：`logiqa2.jsonl`（1572）、`math500.jsonl`（500）、`bbh.jsonl`（6511）、`bbh_fewshot.jsonl`（27任务各3示例）、`metadata.json`。`scoring/` 是独立 gold 前缀，包含三个 `*_gold.jsonl`；仅评分 Gate 读取。父目录还有别的授权范围，不递归下载父目录。

本机实际使用公网 endpoint，未来灵境可根据已批准网络使用相应 endpoint。以下命令只读取推理资产：

```bash
ossutil cp oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/inference/ ./phase12_inputs/ -r --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 20
```

下载后根据 `metadata.json` 的三个 `input_files` 读取全部题，核对各任务数量及唯一 identity。三个评测集的顺序为官方原生文件顺序；BBH 按文件名词典序再按文件内顺序。禁止排序原生 source ID、去重或按完成状态删题。

每行提供 `identity, benchmark, task, source_id, source_index, question, answer_spec, user_message`；LogiQA 还保留原生 `options`。`user_message` 已完整包含零样本指令或 BBH 三个原生 CoT 示例；不要再次拼接 `bbh_fewshot.jsonl`。示例文件供独立核对，gold-free 表示不含**当前测试题**的 target，原生 worked demonstrations 依法定合同含示例答案。

Gate B 以同一 OSS 模型 tokenizer 的原生 `apply_chat_template([{"role":"user","content":user_message}], tokenize=..., add_generation_prompt=True)` 绑定文本和 token。不能套 Thinking2507 模板、裁剪问题/示例或自动改预算。当前数据包无 `input_ids`；Gate A 只记录输入字符长度，实际 token 长度/模板投影由 Gate B 核实。

## 身份与 gold

- LogiQA：`logiqa2/test/{native_id}/row-{zero_based_source_index:04d}`；四组原生 id 碰撞对应不同题，所有1572行保留。
- MATH：`math500/{native_unique_id}`。
- BBH：`bbh/{native_task_filename}/{zero_based_source_index:04d}`；原生文件没有稳定 id，文件版本和原始位置共同绑定。

所有预测、盲提取和评分按 identity 连接。三个 gold 文件的行序和 membership 与对应 input 文件一一相同。BBH 27 个文件是主指标的27个等权任务单元；不要把论文中的23个粗任务与难度变体合并。

## 本地重建和直接回读验证

源原始文件和版本在外层 `资产/数据/phase12/gate_a_20261026T0910Z/`，原始数据不入 Git。使用新 output 目录：

```bash
PYTHONPATH=src python3 scripts/loopscope/prepare_phase12_data.py prepare --source-root /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_20261026T0910Z --output-root /path/to/fresh-package
PYTHONPATH=src python3 scripts/loopscope/prepare_phase12_data.py verify --package-root /path/to/complete-readback --reference-root /path/to/fresh-package
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_data.py' -v
```

`verify` 读取完整8个文件，比较文件 membership、逐字内容、全部 identity 和 gold join；不使用内容摘要。源回溯与真实 OSS 回读证据见源目录 `source_trace_and_readback.json`、`oss_commands.json`，本地完整下载在 `oss_readback/`。发布只新建对象；没有覆盖、删除或修改 ACL。

## 接入前必须保留的事项

完整合同提案位于 `.planning/phase12/loopscope_phase12_contract_proposal.md`，由 planning 最终冻结。选项原文缺陷、重复、精确版本与完整任务清单见 Gate A 报告。MATH evaluator 依赖见 `configs/loopscope/phase12_math_requirements.txt`，final-box reference 版本见评分提案。

本数据包未执行模型、正式评分、GPU 或 HPC。OSS 模型 revision 继续标记 `UNVERIFIED_OSS_COPY`。独立 quota、卡型、卡数、并发和镜像当前资格均不由本文件授权；资源未定不妨碍离线接入准备。
