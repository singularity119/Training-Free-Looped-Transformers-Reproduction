# Gate B 补充3：16卡、每卡32的分布式预检与有限学习率验证

2026-11-05最新平台口径（已直接核对executor用户原话）：用户消息01a1aa7c-3fec-7863-b9a0-1937368fdfa8“重cpu使用灵境”，紧接01a1aa7c-739f-7e40-b253-623d73171b0e“星云只提交训练任务”。因此星云仅提交训练任务（含本次真实forward/backward/optimizer的分布式训练预检和LR短训练），星云全部非终态GPU申请合计≤16；重CPU辅助数据处理在灵境，沿用CPU32/128GiB边界。纯数据处理或独立非训练任务不提交星云。Phase13灵境GPU不计入星云额度、不构成等待依赖。此条覆盖此前“Phase14全部云任务/重CPU也使用星云”的过宽解释。已完成数据/统计成品直接复用，训练batch32×16×1=512、LR验证范围与C/D边界不变。


日期：2026-11-05。按照 [research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，涉及监控/交付读 references/protocol.md。

唯一executor：01a1a7c4-080e-7c33-be71-085adfff602d；planning：01a1a694-bf18-72c1-b457-800c1c80cf38。同一Gate B继续，不创建新Gate。仓库 /Users/singularity/Desktop/tflt_digai/tflt，loopscope；规划核对HEAD 014cb577e387fde976bf9b649d066f3577686c9b，基点祖先通过。工作区已有其他阶段修改和B旁路代码，保留，不覆盖。继承B合同模型、数据、损失和信息边界；本补充覆盖旧总batch256、仅单卡、新LR讨论未下发条款。

## 用户新授权与资源上限

用户明确“按单卡batch32、16卡总batch512做分布式预检，先看显存和吞吐，以及学习率选择，目前的经验是5e-6”，随后明确“现在本项目同时最多用16卡”。据用户随后澄清，本项目在星云的全部运行、排队、启动、取消未确认及受理不明GPU申请合计最多16卡，单任务最多16卡，旧32卡上限作废。16卡任务串行；提交前核对项目其他星云活动任务，若仍占卡则先等待或协调，不自行取消其他阶段任务。不只统计Gate B。星云只提交训练任务，辅助重CPU使用灵境并沿用既有CPU/内存上限。

固定16路数据并行、accumulation1；LoRA/WINDOW每rank microbatch32/global512，FULL按下节用户最新覆盖为microbatch16/global256。不得静默切小microbatch、改累积、降总batch、截短样本或换模型来冒称通过。根据合法资源选满足实测显存的GPU，记录实际型号/节点拓扑；先查可用性与重复提交。允许同Gate最小分布式实现与低风险工程修复、fresh重试，保留失败证据；不授权C/D或恢复旧FULL FROB beta2。

## FULL最新配置：每卡16、总batch256（2026-11-05）

planning已直接核对executor用户消息01a1aae9-a7b1-7fb3-8945-5a5560e88e0f：“改为每卡16，总bs 256”。该新指令覆盖先前FULL mb16/accum2/global512方案。b29 task01a1aad45a523349ba2ecd2646629bf5已由executor live确认FAIL，rank0/8首个SP更新仍OOM，无完整更新；保留失败产物，不能称父进程context为已证实唯一根因。

立即fresh推进FULL DP16×microbatch16×accumulation1=global256，仍优先FULL后WINDOW。LoRA/WINDOW保持DP16×microbatch32×accumulation1=global512。不要把旧累积2配置用于新任务。模型/data/loss/CPU FP32 master/工程LR5e-6不变；准确核对实际256成员、全局监督token分母及原正则定义，clip/optimizer/scheduler按每次完整update各一次。最小针对性计数检查通过即提交，不等待后续LR或报告整理。星云LoopScope非终态合计≤16、重CPU灵境及C/D边界不变。

FULL资源预检：最长4352 SP两次完整更新，CE/FROB各一次完整更新；自然SP前1792条=7×256，2warmup+5timed，按实际成员及长度报告吞吐。与LoRA/WINDOW前3584条的自然测量成员数不同，不将其视为严格同成员吞吐比较。若mb16仍OOM报告，不自行继续降档；独立WINDOW可以接续。

FULL学习率验证：仍两候选5e-6/1e-5、相同train顺序前8192条及原dev1500主指标；因为global256，每候选32次optimizer updates。日程按T=32，W=max(1,ceil(.03T))=1，首步达到候选peak，其后31步cosine到0，保存实际LR序列。LoRA/WINDOW仍T=16、W=1、余15步cosine。预算保持相同样本/监督token，不能把16次FULL更新称为完成8192条，也不为凑相同更新数将其他范围加倍数据。两候选只在各自scope内选择；跨scope表现连同不同batch/更新日程如实披露，不作纯训练范围的因果归因。通过资源和关键计算检查后可直接继续此已明确的FULL LR范围，无需再次批准。

## 第一段：先交显存与吞吐

1. 按用户2026-11-05最新顺序要求（executor原用户消息01a1aa9e-6656-7f71-8bbc-be9b29ffbbd8），当前b27 LORA继续，终态核验并处理必要公共启动问题后，优先FULL全参数组，再WINDOW，依次进行同关键路径16卡真实前向/反向/optimizer预检；不主动取消当前任务，不把“全量训练组”解释为授权C正式训练。先最小分布式连通、各rank样本/梯度归约正确性检查，然后立即实测，不建设通用框架、不重复完整套件。保持BF16模型、现有CPU FP32 master/Adam、checkpoint、K2、CE chunk及损失定义。
2. 每范围以SP作为主要显存压力路径，用已从全部train124619选出的最长4352 tokens样本重复组成对应scope的每卡batch（FULL16，其余32），完成2次非零LR更新，覆盖optimizer状态创建。CE/FROB各做最小完整更新确认实际损失图；正则系数复用具名旧校准配置，仅工程验证、不用工程输出重新选beta。不存在必须补测8192的要求：8192是筛选上限，当前train最大4352。
3. 自然输入使用既有train固定顺序前缀，每rank不同成员、每更新按scope为FULL256/其余512条、不做跨样本attention packing；每范围至少2次warmup及5次计时更新，报告全局与逐rank有效监督tokens/s、有效总tokens/s、完整step时间、allocated/reserved/设备占用峰值、显存余量、GPU利用率、CPU optimizer/传输耗时及通信等待。最长重复形状与自然形状分开，计时排除加载但另外报告端到端耗时。不把padding tokens当有效吞吐。
4. 检查rank/world-size、全局成员/计数、token加权CE与正则原定义的归约、有限loss/梯度及rank更新同步；尤其不能把各rank不等token数的local mean直接平均成global token mean。既有BF16 mb1/2数值诊断仍如实保留，资源结果不自动判数值PASS；解决有材料性的错误后才进入LR比较。
5. 工程LR用5e-6，不代表所有路线已选定。优先交一次非终态 GATE_B_DISTRIBUTED_RESOURCE_RESULT，至少含首个真实受理job与随后三范围表。资源通过后直接接续下面已授权有限验证，无需再问同一权限。若FULL当前mb16/global256仍OOM，保留并说明，不再自行降档；其他独立范围可继续。

## 第二段：有限学习率验证

以5e-6为用户经验主候选，1e-5为唯一对照，LORA/WINDOW/FULL各做CE两个候选，共6项；不假设LoRA与全参最佳LR相同。旧batch32的LoRA候选及结论保留，但本轮不追加其他候选或beta搜索。

共同固定train顺序前8192条（LoRA/WINDOW为512×16更新，FULL为256×32更新），在云端生成/核对成员及监督token聚合，agent不读题文/原始token。每候选同样本、同seed1401、同初始Phase13 OSS副本，从头初始化模型/optimizer；独立短schedule按scope的T=16或32个optimizer updates，warmup均1步达到候选peak，其后T-1步cosine到0，保存实际LR序列。不得复用工程更新或旧pilot权重。此预算为有限短程比较，不声称正式最优；预计约3.4M监督tokens/候选仅估计，最终以实际聚合为准。

使用原dev1500全部assistant监督token加权CE作为主指标，初始基线可按同一路线复用，末态按相同流程完整评估；保留原字段分项诊断。每范围较低dev CE候选为暂选，数值平局选5e-6；报告两者绝对值、相对初始变化、梯度与训练稳定性、实际tokens/steps/耗时，不读GPQA/gold/历史outcome。不据短程结果自动启正式C，也不把旧beta比较移植为global512已验证。OOM或分布式计算错误的run不参与LR排名。

## 交付与停止条件

提交先核身份、配方、资源及去重，受理后再补非阻塞报告。每个任务都有合理有界timeout，避免低利用率失控；同一executor唯一脚本observer覆盖当前job，smoke10分钟/probe30分钟按当前任务调整，正常静默，终态唤醒exact executor继续同Gate，不由planning轮询。

最小实现→关键归约测试→真实16卡资源结果→六项有限LR验证→回传配置建议。无需重新做单卡上限扫描或补18/18旧pilot。文件限B旁路代码、配置、runbook与新证据根；保留模型/data只读、原资产分类与fresh产物根。结束给planning一次 GATE_B_DISTRIBUTED_LR_RESULT；如B所有已授权范围闭合则按协议唯一 GATE_B_FINAL_AUDIT。交付需工具可见送达回执；仅executor本地final不算送达。planning轻量验收关键资源结果、归约正确性及共同数据LR比较；阶段末再综合审计。C/D仍LOCKED。
