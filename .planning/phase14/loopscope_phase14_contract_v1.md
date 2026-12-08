# Phase 14 数据、训练与判断合同 v1

日期：2026-11-04。状态：`PROPOSED_FOR_REVIEW`。第 1 节记录用户已确定项；后续是规划提出的具体规则。CPU 实际规模、模型快照、训练成本等尚未实测，不能当作已冻结运行配置。本文件本身不授予执行、资源或信息开放权限。

第2–3节数据规则按Gate A实现并验收，历史 [Gate A handoff](loopscope_phase14_gate_a_handoff.md) 权限已关闭。第4–5节在当前Gate B按 [B合同](loopscope_phase14_gate_b_contract.md) 的实现、scheduler与诊断澄清启用；实际执行权限只由 [control](loopscope_phase14_control.md) 和当前handoff授予。正式C/D提案不因此获权。

## 1. 已确定的科学范围

| 训练范围 | CE | CE + 谱项 | CE + 总残差能量 |
|---|---|---|---|
| 窗口内 LoRA；原模型参数冻结 | LORA-CE | LORA-SP | LORA-FROB |
| 窗口内原有全部参数；窗口外冻结；无 LoRA | WINDOW-CE | WINDOW-SP | WINDOW-FROB |
| 整个模型全部原参数；无 LoRA | FULL-CE | FULL-SP | FULL-FROB |

FULL 包括窗口外层、embedding、输出头、norm 及模型实际原参数；保持原有 tied weights。九组两轮窗口共享同一套权重，优化器按参数对象去重。唯一正式对照 N0 是同一初始快照的未训练 Native，无 loop、无谱干预。K1、未训练 K2 与短样本训练可用于工程闭环，不加入正式十配置面板。

共同数据只来自 MegaScience；只选 GPQA 相近的物理、化学、生物，不把来源或长度当成 GPQA 等难证明。没有 Native 微调、RL、控制器、额外蒸馏、独立教材库混入或推理时 C2/A/B 滤波。两类全参数组直接进入矩阵，不由 LoRA 初期效果决定保留。

## 2. 数据合同：只让脚本接触题目

### 2.1 输入与可见范围

- 仓库：`MegaScience/MegaScience`；数据 revision：`8df5586005374acba25aecc4f5469ce30fec605c`；文件：`data/train-00000-of-00001.parquet`。
- 预期 schema：`question/answer/subject/reference_answer/source`。先由脚本验证类型和计数，不读取或打印真实行示例。
- 既有 metadata 为总行数 1,253,230，physics 41,410、chemistry 32,150、biology 52,850，候选合计 126,410；subject 为空 602,105。这里只是定位依据，正式值以固定 revision 的 CPU 全量回读为准。
- `source` 预期包括 `textbook_reasoning/natural_reasoning/nemotro_science`，保留实际拼写。必须统计 subject×source，不能从边际计数推断空标签与来源的集合关系。
- 首版仅保留 subject 原值精确等于三个显式标签的行。空标签不分类、不补入，不调用 LLM 或 agent 读题、判难、改题或判答案质量。
- 原始和处理后数据、排除索引、tokenized 数据与完整逐行记录均留灵境 CPU/远端持久化存储。agent 只看 schema、计数、分位数、状态、异常类别及聚合验收；不看训练/GPQA 题干、答案、生成正文或逐题文本日志。
- 日志只输出阶段名、计数、耗时和错误类别；异常捕获不能把原始 row、解码失败片段、prompt、token ID 序列或文本堆栈 dump 到 agent。具体坏记录可写远端隔离工件，由脚本统计。

稳定 identity 使用 `megascience:<revision>:train:<原始全局行号>`。在任何筛选前按固定 Parquet 行组/行序生成，保留源文件与原始行号；不以内容摘要生成 ID，不创建摘要清单。

### 2.2 最小筛选与排重

所有规则在真实扫描前固定，并以纯合成文本验证。按下列顺序记录互斥 first-failure 数及各规则独立命中数，保留守恒账：输入=保留+各项排除。

1. 显式理化生标签；未知/缺失标签分开计数。
2. `question/answer/reference_answer` 均为非空字符串，不把空值转换成 `"None"`。首版要求 reference_answer 是为下面统一终答模板服务，不证明其正确性；同时报告该条件相对只要求 question/answer 的损失量。
3. GPQA 排除输入为已有 Main448 gold-free pool：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json`。上传/转换由脚本完成，不向 agent 展示内容。只投影 identity/question/choices，不读 gold、option_source_indices、历史 correctness 或预测。先核 448 唯一 identity、题干非空、四非空选项的汇总。
4. 比较规范化只用 Unicode NFC、统一换行和连续空白折叠；保留大小写、数字、单位、数学符号、否定词及标点。排除题干精确相等，以及完整 GPQA 题干连续出现于训练 question/answer/reference_answer 的记录。选项集合相同、相同领域/关键词不单独剔除；不做反向短文本包含、语义向量或模糊相似度阈值。
5. 内部按规范化 question 精确分组；每组保留原始行号最小的一条。不同解答仍视为同题，报告多解答组数，不由 agent 选“较好”答案。
6. 用实际固定 tokenizer/chat template 计算完整长度；超过共同序列上限整条排除，不截断监督答案、拼接多题或按组使用不同过滤。首版上限提案为 8,192 tokens；CPU 同时汇总 4,096/8,192/16,384 的保留量，正式上限在 B 前依据覆盖和资源一次冻结。

只声称完成上述机械检查。未检出不能写成语义零污染；改写、翻译、换数值题可能遗漏，答案正确性和独立难度未经审查。仅覆盖实际 Main448，不声称排查整个 GPQA 家族。来源许可和合成解释来源随远端数据 manifest 保留，不把解释包装为人工验收真值。

### 2.3 监督、划分与规模提案

训练渲染统一使用目标 Instruct tokenizer 自带 chat template；不继承 Thinking 模型开关，不人为插入 thinking 标记。字段内容不改写，模板为：

```text
user:
{question}

Solve the problem and end your response with "Final answer: ...".

assistant:
{answer}

Final answer: {reference_answer}
```

`answer` 原文保留，即使含作者已有终答也不通过猜测抽取删除；reference_answer 原文去首尾空白后拼接。所有组同一模板。模板只能保证机械格式一致，不能保证 answer/reference_answer 语义一致。Gate A 必须报告字段缺失和长度影响；若必须改监督字段，先作一次明确合同修订，不用隐藏 fallback。

CE 只覆盖 assistant 内容与其终止 token；user、模板前缀/prompt、padding 不计入监督。样本级边界以 chat template 的实际 token 边界确定，并用合成例验证 causal shift。保留模板文件、tokenizer 来源/版本、特殊 token 配置和标记化统计。

在去重后以 `subject×source` 分层，原始行号排序作为输入，使用固定 NumPy PCG64/seed=1400 按合格行比例分配 dev，最大余数法取整、并以字典序解平局。dev 首版提案为 1,500 题；不按难度或 GPQA 成绩抽样。单例小层保留 train 并报告分配偏差，不复制补齐。没有题目族/教材 ID，不能声称已按教材或语义题目族隔离。

训练候选是其余全部合格行，以 PCG64/seed=1401 生成一个共同顺序。首版正式预算提案为 **每组约 32M assistant 监督 tokens、最多一遍**：取共同序列的最短完整样本前缀达到 32M，最多允许末尾一个完整样本的超出；不跨组改变停止边界。实际共同成员、样本数、监督/总 tokens 在 manifest 明示。若全池不足目标，以实际可用量呈报规划后统一冻结，不循环重复凑 token。

32M、1,500 与 8,192 均为规划预算提案，不是用户既有批准值，也不是已证明足够训练。A 先提供完整计数和 token 曲线；B 用三种范围实测预测成本。正式 C 之前一次冻结共同预算，禁止看到 GPQA 后延长个别组。原 4,500+600 方案不继承。

train/dev、校准子集和开发 pilot 子集均以可读 ID 清单固定；校准 128 题和 pilot 从 train 共同顺序取，绝不从 dev/GPQA 抽。九组共用同一 train/dev 成员和正式顺序，初版训练 seed=1401，数据与模型随机性配置分别记录。

## 3. 数据验收与持久化

Gate A 提案持久化根：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/data/<fresh_run_id>/`；该地址是待确认的本阶段新前缀，不继承旧阶段写权限。

远端最小工件：source manifest、筛选/split 配置、原始数据引用、train/dev/eligible/removed 可读 ID 清单、共同渲染/标记化数据、聚合 summary、独立 verifier 输出。逐行明细不下载到 Mac。进程退出成功后，从持久化位置重新打开成品验证，而非只验内存对象或上传返回码。

验收关注四件事：固定版本与来源计数；过滤守恒与 train/dev 交集；长度/监督 mask/预算正确；成品远端可回读。agent 的验收只消费聚合结果及脚本/配置。原文存在性由脚本验证，不展示题文作“抽查”。不创建额外逐步 receipt 树或摘要绑定。

## 4. 训练运行时与损失提案

共同起点 `Qwen/Qwen3-4B-Instruct-2507`；窗口 `[15,18]`（0-based 闭区间），K=2、block 模式。模型权重/tokenizer 的具体只读来源与 revision 在 B 前统一绑定；十个配置必须引用同一初始快照，不能把历史 OSS 拷贝未核来源冒称精确 HF revision。

定义 `H_(t+1)=H_t+(G_Theta(H_t)-H_t)/2`。两轮不 detach；冻结参数不等于在可训练层之后使用 no_grad。prefill 和 decode 均执行两轮，窗口内按 `(iteration, original_layer)` 分离 KV 槽位、共享权重；窗口外为原生层语义，无额外 stash pass。此架构与旧 first-cache 有差异，必须披露，不复用旧 Loop 分数。

LoRA 提案为 rank=8、alpha=16、dropout=0，仅窗口 q/k/v/o 和 gate/up/down 投影。两个全参数范围不加 LoRA。新增 Phase 14 模型与损失模块；正常注册原层（例如 ModuleList），参数只保留一个拥有路径。注册行为依据 [PyTorch ModuleList](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ModuleList.html)；实际兼容版本须由 B 验证，不以文档版本强制升级环境。

每题有效 prompt token 按 attention mask 与 assistant 起始边界确定，排除 padding 和 special token；保留原有题干/模板中的普通 token。n 个可用位置取 m=min(n,64)：m=1 取唯一位置，否则取索引 `floor(j*(n-1)/(m-1))`，j=0..m-1。无有效 prompt 位置为显式无效输入，不静默给正则零值。

每题每轮 R 为这些位置的 `G(H)-H`，**未乘 1/K**。以训练前同一未训练 K2、固定 128 个 train 校准样本计算：

```text
s_ref = mean_(i,t) ( ||R_i,t||_F^2 / m_i )
L_SP  = mean_(i,t) ( sigma_1(R_i,t)^2 / (m_i * s_ref) )
L_F   = mean_(i,t) ( ||R_i,t||_F^2 / (m_i * s_ref) )
L     = L_CE + beta * L_SP          # SP
L     = L_CE + beta_F * L_F         # FROB
```

s_ref 是所有组共用、训练前固定的标量；不是当前能量的可学习分母。R 不中心化，不跨题拼接。FP32 `torch.linalg.svdvals` 取首奇异值，不复用 Phase 13 detach/to-list 路径。该 API 说明见 [PyTorch svdvals](https://docs.pytorch.org/docs/2.15/generated/torch.linalg.svdvals.html)。谱正则约束的是采样 prompt 残差，不是全序列、decode Jacobian 或稳定性证明。

跨 microbatch/卡数累计时，CE 以当前有效全局 batch 的监督 token 总数归一；正则以样本×K 总数归一，不能平均不同 token 数 microbatch 的局部均值而改变目标。记录 s_ref、总能量、top-1 能量占比等聚合诊断；指标改善不替代任务成绩。

## 5. 优化、开发预算与工程验收

首版建议：BF16、无量化、AdamW，betas=(0.9,0.999)、eps=1e-8、weight_decay=0、clip_grad_norm=1、warmup_ratio=0.03、cosine schedule；有效 batch=32 条完整序列，microbatch/累积/分片由实测选择。最终不足 batch 按其实际 token/样本数归一。禁跨样本 attention packing。

每范围 CE 学习率候选两档：LoRA `{5e-5,1e-4}`，WINDOW/FULL 各 `{5e-6,1e-5}`。各候选从共同初始快照训练同一 1M 监督 token 前缀、同 seed；按 dev token-weighted CE 最低选取，平局选较小 LR。本范围三损失共用选定 LR；这是有界开发，不是额外正式评测组。

SP/FROB 分别按该范围可训练参数上固定校准批的正则梯度范数/CE 梯度范数目标 `{0.01,0.10}` 得到两档 beta，算法为 `beta=r*||g_CE||/||g_reg||`。各自从初始快照运行同一 1M 前缀，用同一 dev-CE 规则选取；平局取较小 beta。每项最多两档，不用 GPQA 选系数。零/非有限范数先查实际梯度通路，不设置隐藏 epsilon 来假装标定成功。s_ref/beta 一经选择固定。

正式训练从初始快照重新开始，不从 pilot 续训；使用完整共同 token 预算的 **末尾 checkpoint** 评测，不按 GPQA 或组间表现挑选早期 checkpoint。开发总额为 6 个 CE LR pilots + 12 个正则 pilots，各 1M 监督 token；先在 B 资源方案中计价，当前执行范围以B合同和handoff为准。若预算不能容纳，在开始开发前统一修改候选数/预算，不悄悄只给部分组更多机会。

最低充分工程检查：

1. 三范围真实参数清单/数量、共享对象与 optimizer 去重；FULL 窗口外代表参数确实更新。无需每个 embedding 行或 LoRA 零初始化因子首步均非零。
2. 未训练 K1 对 Native；K2 调用数与 Euler 更新；同序列整段、分块 prefill 和逐 token logits 在预先记录的 dtype 容差内对齐。
3. CE mask/shift 与九组配置路由正确；冻结参数不更新、后续冻结层保留输入梯度、两轮可反传。
4. 同输入正则梯度有限且实际影响梯度；SP/FROB 的 m/K/s_ref 标度符合公式。
5. 三种保存形式新进程重载、参数集合和 logits 闭合；不能遗漏窗口或全模型已更新权重。
6. 三范围真实 forward/backward/step 与代表性上尾长度显存/吞吐；SP 覆盖 64 行路径，其他两损失各有实际 smoke。若用 activation checkpointing/分片，验证受影响的 loss/梯度/保存路径。

先固定短输入数值容差再看差异，不能为通过检查不断放宽。小样本训练损失下降只是训练链路检查，不作为泛化证据。OOM 可降低 microbatch、增加累积或使用已获权分片，但不按某组截短数据、减 token 或改变有效 batch。正式资源/GPUh 上限由实测后单独绑定。

## 6. 统一评测与去留提案

首版采用一个固定训练 seed，共九次正式训练；不声称跨 seed 稳定。若用户选择多 seed，须在 C 前对全部九组统一改合同和成本，不能只重复赢家、把同题多 seed 当独立样本或对跨 seed 均值直接用二元 McNemar。

主评测为已有 GPQA Main448，保留现有 identity/选项顺序。它已用于开发，本轮是开发性去留实验，不重新切分伪称未见确认集。首版不新增评测集。

所有十配置在同一固定环境、BF16、greedy (`do_sample=false`)、`max_new_tokens=8192`、相同 EOS 和模板下 fresh 生成；共同输入长度边界在运行前由脚本检查，超限不按组截断。Native 使用原生缓存，九组用已验收 Phase 14 缓存。建议评测模板：

```text
Answer the following multiple-choice science question. Explain your reasoning,
then end with exactly one line: Final answer: X, where X is A, B, C, or D.

{question}

A. {choice_0}
B. {choice_1}
C. {choice_2}
D. {choice_3}
```

不提供 few-shot，不使用历史生成/正确率选模板。生成 token 解码为文本后，取去除空白的最后非空行，完整匹配 `Final answer: ([A-D])`，允许冒号后空白及末尾一个句点。无匹配为 U，不取推理中最后出现的任意字母；用合成正负例预先冻结 parser，不能因最终分数改规则。

十配置 4,480 条有效运行记录完成并封存提取后，脚本才连接获权 gold；agent 只读汇总。截断但有合法终答者按规则评分并单列截断标记；基础设施缺失/损坏为 invalid，不混成 U，不删除分母后宣称完成。

主要指标 C/N（N=448）；W 为提取到错误选项，U 为未决，分别报告 C/W/U/N、C/N、(C+U)/N、提取率、截断率、长度分位数与成本。二元检验记 C=1、W/U=0，只表示“已确认正确”，不将 U 描述为确定答错。

九组分别对同轮 N0 构成唯一九项 primary family：双侧 exact McNemar，Holm α=0.05；报告 discordant gain/loss、正确题数差、百分点差，以及按题目配对 bootstrap 10,000 次/seed=1402 的逐项 95% CI。CI 是逐项区间，不是九项同时覆盖。Holm 的 family-wise 含义依据 [R 官方说明](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)。

**规划建议的继续标准：至少一组 Δ(C/N)>0 且 Holm p<0.05。** 本版没有额外绝对 pp 门槛，不擅自设 2pp；若用户需要最低实际收益阈值，必须在 C 前增订。统计继续不代表成本已满足部署要求。

九组正确完成冻结训练/评测预算且没有一组满足标准时停止。不能把不显著表述为等效或无效，也不能把 448 题对小收益的检出局限藏起来。同范围 SP 对 CE/FROB、跨范围成本收益只作描述性解释，不自动另开显著性 family，不要求 SP 获胜。

## 7. 冻结时点与本轮缺项

| 时点 | 必须冻结或核实 |
|---|---|
| A 真实扫描前 | 数据 revision、显式标签、字段/排重规则、日志可见范围、CPU 资源与远端新路径 |
| A 退出/B 入场 | schema/实际计数、source×subject、模板/tokenizer、split/候选清单、长度曲线、模型来源与 B 权限 |
| B pilot 前 | cache/runtime 方案、数值容差、seed、有限候选与等额开发 token、dev 选择规则 |
| C 入场前 | 实测成本与 GPUh、共同正式成员/顺序/token、长度/batch、选定 LR/beta/s_ref、末尾 checkpoint、完整九组、正式继续标准 |
| D 生成和评分前 | 同轮 Native、十配置生成协议、448 identity、parser、invalid 处理、九项 family、统计实现和 gold 开放时点 |

实际完成状态只见control和对应验收记录；A真实CPU数据与tokenizer已有验收，B模型权重来源、训练路径和资源测量须逐项取得实证。不得把尚未运行的训练/评测提案描述成已实施或已验证。
