# 五基准：Qwen3报告提示与rollout准备修订

这是原followup数据包的增量revision，不是新推理合同。旧包、评分器、候选模型、当前C的8192greedy和资源均不变。权威来源是Qwen3 Technical Report **2505.09388v1**；机器提案为 `configs/loopscope/phase12_qwen_alignment_proposal.json`。

| 基准 | 报告提示事实 | 每题独立生成数 | 本轮可实施准备 | 未确认 |
|---|---|---:|---|---|
| AutoLogi | §4.6未给逐字prompt/shot/roles | 未报告 | 保留作者原生英中prompt及格式例 | Qwen exact prompt、n、聚合 |
| AIME2025 | §4.6两卷共30题，未给逐字prompt/shot | **64** | 保留OpenCompass boxed参考；生成1920条rollout身份规范，按平均accuracy聚合 | Qwen exact prompt/roles，实际seed/mode |
| ZebraLogic | §4.6未给逐字prompt/shot/roles | 未报告 | 保留作者grid模板和其原生demo；辅助MC仍独立 | Qwen exact prompt、n、聚合 |
| LiveCodeBench v5 | non-thinking用官方推荐；thinking撤销只允许程序输出的限制 | 未报告 | 两模式分别记录规则；旧generic作者参考无该限制，不捏造另一个Qwen baseline | 精确variant/roles/mode/n；报告同集 |
| SuperGPQA | **§3.3 Base评测5-shot CoT** | 未报告 | 作者五例均含推理、与测试无重叠，完整物化5-shot CoT | Qwen是否同五例/模板/roles；Base采样设置 |

来源：[§3.3](https://arxiv.org/html/2505.09388v1#S3.I2.i1.p1.1)、[§4.6数学/文本](https://arxiv.org/html/2505.09388v1#S4.I5.i3.p1.1)、[§4.6 coding](https://arxiv.org/html/2505.09388v1#S4.I5.i4.p1.1)。最多八次的语境是CodeForces/Elo，另有官方CodeElo源码佐证，**不是LCB n=8的证据**。未知n保持null/NOT_REPORTED，不默认1。

## 增量包与旧包组合

旧包URI：

```text
oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/
```

新增量URI：

```text
oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_qwen_alignment_20261027T065936Z/
```

新包 `inference/source_overlay.json` 列出五个实际input URI。只有SuperGPQA改用新 `supergpqa_5shot_cot.jsonl`；其他四套原inputs及所有scoring仍引用旧包。`supergpqa_5shot_examples.jsonl` 标记作者五例已在user_message内，不能再次prepend。原生YAML只作版本参考；user_message已一次format完成，不再对其做format。

作者chat参考是**完整五例加当前题packed为一条user文本**，不是把五例展开成11条chat消息。Base作者路径则plain completion。实际候选模型和chat wrapper仍需正式合同绑定，不因报告§3.3而改成Base。新prompt只能称shot/CoT设置对齐，不能称Qwen精确demo模板已证明。

`aime2025_rollout_manifest.jsonl` 仅含原sample identity与rollout_index、rollout_id、来源位置；不含预测/答案。每题索引0–63，共30×64=1920。未来执行join key为未来cell_id+rollout_id，未来model/panel/seed未设。不得用64次相同greedy重复冒充独立采样。

完整等量采样的平均accuracy为：

\[
100\cdot\frac{1}{30}\sum_{i=1}^{30}\frac{1}{64}\sum_{r=0}^{63}\mathbf{1}[\mathrm{correct}_{i,r}]
=100\cdot\frac{\mathrm{correct\ count}}{1920}.
\]

不是pass@64、投票或best-of-64。保留全部计划身份；解析失败/timeout按既有失败口径留分母，工程missing必须显式标无效并按授权补齐，不能只对成功返回子集声称完整成绩。本次不改parser或读取任何结果。

## 采样和输出上限只作有scope的参考

[报告§4.6](https://arxiv.org/html/2505.09388v1#S4.SS6.p3.1)的后训练thinking参考为temperature0.6/top_p0.95/top_k20；non-thinking为0.7/0.8/20/presence penalty1.5。thinking的presence1.5只明确用于两个写作任务，不能给本五套默认1.5或0。两模式输出上限一般32768，AIME24/25为38912。

这些不是当前C配置修改，也不能直接移植为SuperGPQA §3.3 Base设置。配置中的effective_sampling_parameters与selected_mode均留空，inference_ready=false。AIME n64已确证，其余n、精确Qwen提示与roles未知项应在后续合同中明确选择，不能由worker默认值填补。

## 最少CPU检查与重建

旧数据根：外层 `资产/数据/phase12/gate_a_followup_20261027T045509Z/`；本轮新根 `资产/数据/phase12/gate_a_qwen_alignment_20261027T065936Z/`。

```bash
PYTHONPATH=src python3 scripts/loopscope/phase12_qwen_alignment_prepare.py --old-root /absolute/old-data-root --output-root /absolute/fresh-alignment-package --proposal configs/loopscope/phase12_qwen_alignment_proposal.json
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_qwen_alignment.py' -v
```

只核实变动prompt、五例原文/CoT/隔离、保留字段和1920展开身份；不重审72对象旧包。新OSS对象完整回读直接比较，不生成摘要。没有模型、GPU、调度、评分outcome或当前C变动。
