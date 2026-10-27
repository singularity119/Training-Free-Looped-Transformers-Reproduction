# Gate A Qwen alignment：报告v1提示与rollout证据

2026-10-27；有界只读证据子任务。parent负责整合、prompt实现、OSS/Git及终态。本文件没有授权或执行新推理。

主来源锁定 [Qwen3 Technical Report v1](https://arxiv.org/html/2505.09388v1)（2025-05-14）；没有用新版报告替代。原始HTML与机器事实存放：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_qwen_alignment_20261027T065936Z/report_evidence/`。派生报告不直接引述论文英文句子。

## 五套可确定与未报告项

`NOT_REPORTED`表示v1没有明确交代，不能填为默认1，也不能用基准作者常用配置替代Qwen实际设置。

| 基准 | v1明确的提示事实及scope | 每题n与聚合 | 尚未确认 |
|---|---|---|---|
| AutoLogi | §4.6将其列为后训练文本推理评测；没有给shot或明确CoT提示文本 | n、聚合均NOT_REPORTED | 精确模板、system/user/assistant分配、fewshot、seed均NOT_REPORTED |
| AIME2025 | §4.6每年I+II共30题；未给精确prompt或shot | 每题64次；平均accuracy。等量完整采样下等于1920个正确性指示的平均，不是pass@64或投票 | 精确模板、roles、fewshot、seed未报告 |
| ZebraLogic | 与AutoLogi同一§4.6文本推理段落；没有逐字模板或shot | n、聚合均NOT_REPORTED | 精确模板、roles、fewshot、seed均NOT_REPORTED |
| LiveCodeBench v5 | §4.6 non-thinking沿基准推荐prompt；thinking修改prompt以撤销只能返回程序的限制，允许推理；报告描述日期2024.10–2025.02 | **n与聚合NOT_REPORTED；不能填8** | 官方推荐prompt具体variant/角色/shot/逐题成员、实际rollout数均未给；作者模板至多是实现参考 |
| SuperGPQA | **§3.3 Base评测**明确5-shot CoT | n、聚合均NOT_REPORTED | 五例身份/顺序/CoT文本、精确模板与roles未给；作者5例是否等于Qwen五例UNVERIFIED |

定位：SuperGPQA见 [§3.3 general tasks段](https://arxiv.org/html/2505.09388v1#S3.I2.i1.p1.1)；AutoLogi/AIME/Zebra见 [§4.6数学与文本推理段](https://arxiv.org/html/2505.09388v1#S4.I5.i3.p1.1)；LCB见 [§4.6 agent/coding段](https://arxiv.org/html/2505.09388v1#S4.I5.i4.p1.1)。对应web文本定位为L138、L431、L435–436；HTML anchor为直接来源，工具行号仅辅助。

## 最多8次的指代

§4.6的agent/coding段先说明LCB提示，再转到CodeForces/Elo，随后才说明每题最多8次。**按段落指代应归CodeForces，不能外推LCB**；这是对原文语境的解释，另有Qwen官方CodeElo源码佐证。

固定 [QwenLM/CodeElo/main.py@0bffc84f0477abe5fd641d4cb4c859318a572c70](https://github.com/QwenLM/CodeElo/blob/0bffc84f0477abe5fd641d4cb4c859318a572c70/main.py#L89)：L72取得CodeForces比赛问题，L89逐题`range(8)`，L104提交到CodeForces接口，L129计算Elo。它支持CodeForces范围判断，但不是Qwen3报告某次实际运行配置的逐项证明。

LCB保持n=NOT_REPORTED；AutoLogi/Zebra/Super也不能由本段得到8。AIME的64是独立明确说明，不与CodeForces最多8或表21的探索性pass@64指标混用。

## Sampling与长度的适用范围

来源：[§4.6统一采样/输出限制段](https://arxiv.org/html/2505.09388v1#S4.SS6.p3.1)（web文本L457–458）。这是**Qwen3后训练评测**的模式级设置：

| 模式 | temperature | top_p | top_k | presence penalty | max output length |
|---|---:|---:|---:|---|---|
| thinking | 0.6 | 0.95 | 20 | 1.5仅明确用于Creative Writing v3与WritingBench；本次五套不能默认同值，也不能推断为0 | 一般32768；AIME24/25为38912 |
| non-thinking | 0.7 | 0.8 | 20 | 1.5 | 一般32768；AIME24/25为38912 |

报告说的是输出上限，不是输入context length，也不是只限定thinking段长度。seed schedule、repetition_penalty、min_p、各基准额外stop串未在该段给出。presence penalty和repetition penalty不能互换。

该段可作为AutoLogi/AIME/Zebra/LCB后训练模式的参考；**不能跨scope自动赋给§3.3的SuperGPQA Base评测**。Base那套的采样参数、输出上限及n在报告v1没有由此闭合。五基准后续实际候选仍须另冻结模型、mode、资源和预算；本次不改当前C的8192greedy。

## Role、CoT与附录的限度

[§4.3 chat template段](https://arxiv.org/html/2505.09388v1#S4.SS3.SSS0.Px2.p1.1)与表9描述模型的一般模式切换机制；可在user或system输入切换thinking/non-thinking，不能据此证明五套评测各自使用的消息角色、是否有system，以及fewshot插入位置。Base的5-shot CoT也不自动等于某个chat message排列。

附录只有额外长上下文与多语结果，未给这五套完整prompt/rollout附录。[A.1.1](https://arxiv.org/html/2505.09388v1#A1.SS1.SSS1.p1.1)的thinking budget8192是**RULER长上下文评测**专用，不能当本次五套输出预算；[A.1.2](https://arxiv.org/html/2505.09388v1#A1.SS1.SSS2)也没有补齐这些配置。

## 必要官方代码核查及缺证范围

Qwen官方公开库固定快照 `7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e`：

- [eval/README.md](https://github.com/QwenLM/Qwen3/blob/7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e/eval/README.md)只列ARC-AGI1、Qwen3-235B-A22B-Instruct-2507复现。
- 同快照eval/configs与eval/data目录只公开ARC-AGI配置/数据，本次未发现五套报告v1精确模板或rollout设置。没有读取eval/output或eval_res中的模型输出。
- 该代码快照晚于报告v1，只作当前可访问公开代码的查证边界，不能反推历史代码从未存在。查报告发布日期前GitHub commit API遇HTTP403限流；改用无需凭据的公开HTTPS文件和固定revision取证，没有Git/browser操作或代码执行。
- 没有把Qwen3-Coder、QwQ-Preview、基准作者默认、第三方复现参数或新模型卡当作Qwen3-v1精确设置。

因此已证实的准备修订只有：AIME每题64并平均正确性；SuperGPQA对齐5-shot CoT这个设置级事实；LCB分模式记录提示限制差异。精确prompt实现与来源demo的可实施选择由parent继续处理，并明确UNVERIFIED部分。另三套n保持NOT_REPORTED，不制造n=1或n=8。

## 证据文件与检查

`report_evidence/paper_facts.json`保存10个定位事实、数字scope、NOT_REPORTED字段、两个官方代码revision及取证限制。10个定位的HTML id均在下载的v1 HTML中直接检查存在；CodeElo关键行由固定原文件直接读取。原始v1 HTML、官方Qwen3公开页面/目录及固定README、CodeElo固定README/main.py均在同目录，无模型/数据/预测输出。

未使用browser/CUA、HPC/SSH/VPN、GPU/模型、调度、权重、凭据、内容摘要、未知代码执行；未改旧包、Git、OSS、control、当前C实现或发终态。所有新资产仅在本轮report_evidence，仓库仅新增本事实报告。
