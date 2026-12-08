# GATE_B_HANDOFF：Trainable-Preflight

2026-11-06最新条件恢复：planning直接核对用户消息01a1ad17-54a3-7e21-9576-cf60d451e3c4要求脚本监控expr_13652_Qwen3VL8B_shortv1_sft_native42_r5_20261106024510，结束后继续本项目；随后消息01a1ad17-fbed-7691-9695-8e1a2e7e4918明确失败/停止也继续。executor定位task01a1ad07895ecd83d112355445a986bd，须确认exact名称/ID绑定。恢复条件为该任务已确认终态（成功、失败或用户停止均可）且不再占用资源；查询错误/unknown/取消未确认不触发。唯一B脚本observer只读观察外部依赖，不停止/修改/重提外部任务。触发后唤醒exact B executor核星云LoopScope非终态GPU准入≤16，fresh接续中断FULL FROB两档→FULL SP两档→B交付验收→独立C FULL CE全train124619/1epoch，不需新许可。不恢复旧b35为成功证据，不改参数/预算，等待期间不提交新GPU任务。此条覆盖先前无条件暂停及成功才恢复的解释。

2026-11-06最新用户暂停（最高优先级）：planning已核对executor用户消息01a1ad01-c6bc-7ff3-a825-445042800b8f“我要暂停一下本项目的用卡，之后再告诉你重提”，及01a1ad02-04a9-7892-8529-ca5fa05fa709“我已经手动停止”。暂停本项目所有新GPU提交、重提和自动GPU接续；FULL SP及C FULL CE虽有历史授权，暂停期间均不得提交，须用户明确恢复。当前b35由executor只读确认用户手停终态、关闭observer并保存partial证据，不重复发送停止命令、不自动恢复。此前模型/数据/参数决定保留，暂停不是Gate失败或PASS。不修改其他项目任务。

2026-11-06最新顺序见[补充5](loopscope_phase14_gate_b_full_sp_supplement_5.md)：当前FULL FROB后做新配置FULL SP两档，再B验收及独立C执行已授权FULL CE全train1epoch。不等待其他四对，不由B跨Gate。

2026-11-06最新增补：已授权[当前FULL FROB两档比较](loopscope_phase14_gate_b_full_frob_supplement_4.md)，覆盖旧禁止补FULL FROB的条款仅在此新比较范围；旧b18不恢复，不扩其他五对。正式全train124619/1epoch/FULL优先已由用户明确，仍需B验收后独立C执行。

最新FULL配置：用户已覆盖为16卡×mb16×accum1=global256，旧accum2/global512撤销；LoRA/WINDOW保持global512。FULL先预检，LR共同8192样本对应32更新/warmup1+cosine31，详见分布式补充3。


2026-11-05最新平台口径（已直接核对executor用户原话）：用户消息01a1aa7c-3fec-7863-b9a0-1937368fdfa8“重cpu使用灵境”，紧接01a1aa7c-739f-7e40-b253-623d73171b0e“星云只提交训练任务”。因此星云仅提交训练任务（含本次真实forward/backward/optimizer的分布式训练预检和LR短训练），星云全部非终态GPU申请合计≤16；重CPU辅助数据处理在灵境，沿用CPU32/128GiB边界。纯数据处理或独立非训练任务不提交星云。Phase13灵境GPU不计入星云额度、不构成等待依赖。此条覆盖此前“Phase14全部云任务/重CPU也使用星云”的过宽解释。已完成数据/统计成品直接复用，训练batch32×16×1=512、LR验证范围与C/D边界不变。


最新授权见 [分布式补充3](loopscope_phase14_gate_b_distributed_supplement_3.md)：每卡32/16卡/global512，项目总并发16卡，先资源后有限LR验证；覆盖本文历史单卡/256/未派发条款。

```text
COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
PROJECT=LoopScope
PHASE=14
GATE=B
PLANNING_THREAD=01a1a694-bf18-72c1-b457-800c1c80cf38
AUTHORIZED_EXECUTOR=01a1a7c4-080e-7c33-be71-085adfff602d
EXECUTOR_TITLE=第14阶段-Gate B-LoopScope-Trainable-Preflight
EXECUTOR_MODEL=gpt-6-astra
EXECUTOR_THINKING=low
GPU_PLATFORM=NEBULA
HEAVY_CPU_PLATFORM=LINGJING
GPU_CONCURRENT_MAX=16
GPU_PER_TASK_MAX=16
SUBMISSION_GPU_ACCOUNTING=NEBULA_PROJECT_ALL_NONTERMINAL_REQUESTS_MAX_16
NEXT_GATE_C=LOCKED
FORMAL_GPU_TARGET=16
FORMAL_GLOBAL_BATCH=LORA_WINDOW_512_FULL_256_USER_SELECTED
CURRENT_ADDED_PROBE=THREE_SCOPES_16GPU_DISTRIBUTED_AND_LR
DISTRIBUTED_SUPPLEMENT=loopscope_phase14_gate_b_distributed_supplement_3.md
CAPACITY_SUPPLEMENT=loopscope_phase14_gate_b_capacity_supplement_2.md
CAPACITY_ACCUMULATION=1
CAPACITY_ENGINEERING_BATCH=ACTUAL_MICROBATCH
CAPACITY_STOP=MEASURED_OOM_THEN_BOUNDED_BOUNDARY_REFINEMENT
```

2026-11-05。用户先明确“b使用灵境，同一时间32卡预算上限，每个任务最多16卡”，随后在下发前要求查阅全局审计，最后明确覆盖平台为“训练任务提交星云执行”。**GPU训练及其前后向/保存重载预检均改到Nebula星云；繁重CPU统计仍在灵境；32/16卡上限不变。** 规划已将全局审计纳入 [B合同](loopscope_phase14_gate_b_contract.md)。当前exact executor已确认尚未提交或受理任何B GPU/CPU云任务，占用0；不需要迁移或重复提交旧B作业。

该授权承接已向用户说明的B工作：实现、真实GPU预检、资源实测、18个×约1M监督token的有限开发与结果验收；不是只做静态建议，也不授权C九组正式训练或D评测。最新用户要求的 [单卡microbatch补充](loopscope_phase14_gate_b_single_gpu_microbatch_supplement.md) 已纳入：正式16卡/global batch暂定256，当前只增补三范围单卡工程测量，原18pilot不改，不提前执行16卡或batch256科学桥接。本文及补充送达后可直接按星云路径继续，无需重复索取相同权限。

必须实际读取 `research-gate-orchestrator` 的SKILL.md及references/protocol.md、AGENTS.md、当前control、本handoff、B合同、科学合同v1第4–5节和A验收。临时PENDING_BINDING只允许只读准备；看到control和本文件同一真实thread ID及规划绑定消息后才执行。问题及ordinary operational permission只报告planning，不绕过planning直接向用户停摆。按明确调用的Gate协议获权向exact planning交付、接收补充，并由observer恢复本executor；不发给其他联系人。

子代理最多3个同时活动，只能当前B内窄任务；不得独立Git整合、云端写入、GPU提交/取消、跨Gate或发终态，不能替代本executor。无嵌套委派例外。单一后台脚本覆盖当前job集合并精确恢复本executor；唯一 `GATE_B_FINAL_AUDIT` 或真正材料性 `BLOCK` 送planning并确认投递。工具投递失败保留 `TERMINAL_DELIVERY_UNCONFIRMED` fallback；本地final不等于送达，不自行PASS。

## 准入、来源与工作区

- A已PASS：`loopscope_phase14_gate_a_acceptance.md`，task5026873/job4452343 COMPLETED，活动CPU/GPU均0。复用其成品和校准/成员清单，不重开A、不重新筛选或覆盖A。
- 仓库 `/Users/singularity/Desktop/tflt_digai/tflt`，branch必须精确 `loopscope`，准备时HEAD `014cb577e387fde976bf9b649d066f3577686c9b`；依据AGENTS核路径/分支/ancestor/dirty。旧设备路径按 `docs/new_device_handoff.md` 映射。其他阶段dirty保留，不reset/stash/清理。
- 初始模型按用户最新指定为Phase13推理同一OSS checkpoint：`oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/`，来源 `USER_DESIGNATED_PHASE13_OSS`、revision `UNVERIFIED_OSS_COPY`。这覆盖原先HF精确权重revision准入；停止HF/mirror权重下载，不再索要cdbee证明，也不得冒称已验证。A tokenizer仍保留cdbee身份并做B合同规定的最小兼容核查。数据、K2、loss、pilot与诊断不变，真实内容只由云端脚本处理，agent只读聚合。
- A数据根 `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z/`，灵境对应 `/jindofs_temp/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z/`。星云须实际核验OSS/Jindo访问方式，不能假定同名挂载可用；可在云节点本地scratch暂存训练所需文件或使用已验证远端读取adapter，数据不经Mac，不改变A成员/token/mask。原始source仅在必要CPU格式统计时按A的a4引用只读，不修改源manifest。

## 允许的实施与云操作

最新容量执行规则以 [容量补充2](loopscope_phase14_gate_b_capacity_supplement_2.md) 优先：立即测三范围实际单卡batch至OOM上限并细化边界；取消容量固定batch32、mb≤32、90%预测停止及2%梯度对齐作为容量前置。原诊断证据保留，数值未闭合的资源结果明确标记，不据此宣告正式数值通过。总bs初步256，学习率验证仍讨论完再下发；原pilot不改。

- 新增 `src/tflt/loopscope/phase14_train*.py`、`phase14_model*.py`、`phase14_loss*.py` 等B旁路模块，`scripts/loopscope/phase14_train*`/`phase14_preflight*`/`phase14_format*`，对应纯合成测试、`configs/loopscope/phase14/`新配置、`docs/loopscope_phase14_train.md`，以及 `.planning/phase14/gate_b/<fresh>/` 和仓库外 `资产/报告/phase14/gate_b_<fresh>/`。可作CLI显式opt-in小注册；不改旧wrapper/strategies/cache/config、旧实验或A已接受实现语义。
- 可在单目的本Gate文件提交前列清单并检查；无自动push、远端Git权限变更、main修改或覆盖他人dirty。不需要为了交付反复整理旧仓库。
- 云端新写根限定 `.../tflt/phase14/gate_b/<fresh>/`（包、日志聚合、monitor元数据）、`.../tflt/phase14/models/Qwen3-4B-Instruct-2507/<revision>/`（固定模型）、`.../tflt/phase14/train/gate_b/<fresh>/`（pilot checkpoint/成员/诊断）及同源Jindo根。确认实际挂载映射；A/Phase13及其他阶段全部只读、不取消其任务。
- 允许只读加载/云端暂存用户指定Phase13 OSS模型、B数据读取和GPU前后向/小规模生成工程检查、依赖安装在当前任务环境、代码/配置上传、星云GPU任务与灵境辅助CPU任务的提交/查询、当前B任务的证据保留低风险修复及fresh重试。原模型不覆盖，训练产物写fresh根。受理不明先查同名任务，不能盲重提；失败attempt保留，成功数据或已有效pilot不为工程重提而全量重跑。
- 小型metadata/脚本本机可读写；权重、完整数据、逐行输出不经Mac。所有重CPU格式/成员处理在灵境CPU进行；允许一个CPU-only辅助任务，最多CPU32/128GiB，完成即释放。不继承A的120CPU并行额度。GPU实例正常配套CPU/内存按实规格核实，不用宿主可见CPU替代获配量。
- 不连接HPC、不使用星云以外的GPU平台、不改旧任务；只用内置浏览器。CLI/API优先，若必须浏览器，不能切Chrome等其他浏览器。阿里代码平台访问先读本机README并whoami，不输出凭据。

## 资源与提交

星云同时GPU上限32、每任务最多16沿用用户给定上限，不要求耗满。为避免排队同时启动越界，按本B所有已受理未终态/受理不明任务的申请卡数合计≤32控制提交；终态/取消确认后才释放。可以两个≤16任务并行或更小任务组合；总卡数由worker_count与每worker实际GPU资源相乘核实，不把worker数或百分之一资源字段当作总卡数。

实际选择当前账号可用且兼容的星云NVIDIA训练资源、项目/队列和MDL镜像/算法。卡型依据实际可用性、显存/吞吐和完成时间选择；没有理由默认申请16卡或跨硬件混用数值环境。先核当前权限、worker资源与镜像/启动器，记录选择，不静默使用PPU或未经验证的vendor栈；不自动创建项目、扩权或切换无关队列。硬件/精度变化须核受影响路径。

GPU任务读取 `/Users/singularity/.agents/skills/nebula-train/SKILL.md`，使用已配置的nebula-cli核当前版本、run mdl参数、项目/queue/user、worker_count、cluster JSON、镜像/算法、入口/user_params、OSS输入输出；只读核实后在范围内直接提交。未推送的本地B代码必须通过实际上传包进入任务，不能以旧Git HEAD代替真实运行包。cluster单位按当前CLI核实，0.1.3历史规则gpu:100=1卡仅作线索。`public_pool_job_type=queuing`如实际采用则标注弹性队列，并与任务QUEUEING状态分开。

读取任务状态时过滤可能含凭据的原始提交命令，只输出安全任务ID、状态、队列、worker资源、时间/Logview；不打印、复制或持久化token/AccessKey。任务名按nebula-train可追溯规则，并保留简短中文目的/模型/数据/修复说明。仅辅助CPU任务继续读取 `/Users/singularity/.codex/skills/quake-train/SKILL.md`；A灵境挂载不能直接证明星云访问或镜像。用户已明确采用Phase13 OSS模型并保留UNVERIFIED来源身份，但Phase13跳过预检和配额不继承。本授权涵盖在32/16范围核选适配资源并提交，不为同范围每个工程选择再问用户。

先提交最小真实短预检（原则上<30分钟），覆盖shell/import/模型加载/前后向/写入与新进程重载。有效预检与代表性资源证据成立后，才扩展有限pilots。更换launcher、分片、cache或producer关键路径时只重查受影响项；launcher修复先一个canary，不直接重铺任务批次。

预检后记录18pilot及C九组的GPUh估算，再执行B已获范围；用户未另指定累计GPUh数值，不将32卡解释为32GPUh，也不据此要求重复授权同一有限工作。工作量上限是合同既定18个有效pilot加最低充分预检/校准及单卡microbatch补充限定的工程步数；不得扩候选或为不佳dev结果追加预算。各任务设置基于预估时长的有限timeout及进度监控，零进展/异常由executor处置，不让任务空转到无限期。超出32/16或需要变更科学时回planning。

## 必须完成与停止加固

用户最新明确原FULL FROB beta2被平台低利用率自动终止后不用重提：恢复权限关闭，不申请例外，保留17项完整和1项中断证据。本文旧18项完整性要求由此覆盖，不能据缺失项声称FULL FROB两候选选择完成；不再为补齐旧pilot阻挡容量交付。最终报告列明全部18个原槽位及各自状态即可。消息与原因见control及`gate_b/full_pilot_platform_termination.md`。

以B合同第7节执行：模型/数据入口和CPU格式统计 → 最小短序列实现验证 → 上尾长度/多卡/保存形态实测 → 18pilot → 配方/成本交付。必须覆盖缓存位置、全有效位置logits、梯度/参数共享更新、checkpoint无副作用、SP/FROB标度、重载、代表性显存，以及共同pilot/dev选择规则。

最小实现为B旁路模型/损失/训练入口，不造通用训练框架。纯逻辑/模板用tiny合成测试；需要torch/模型前后向的检查在星云，重CPU数据统计在灵境。CLI名称由executor实现后固定并记录真实命令与exitcode，不为拟定接口重构。已有A验证直接复用；普通全仓测试最多在有广泛回归风险时一次，不进行重复全套/手工篡改矩阵。

一旦关键路径与资源证据足够，即推进当前已授权工作；尺度与格式统计只解释，不新增判优阈值或改组。规划轻量验收计算正确性、有限开发规则及用户明确关闭项、资源与产物；更广阶段综合审计留到D。用户关闭项如实披露，不为此重提或冒称完整pilot；未显著改善dev不是工程BLOCK。

## 单一监控、恢复与交付

使用 `/Users/singularity/.codex/skills/script-task-monitor/SKILL.md` 的纯脚本observer，正常不唤醒模型。仅一个实例和锁覆盖B全部活动job；exact executor/planning、job集合、root与恢复动作写配置。队列期即纳入观察，不能让API受理后无人接续；短预检10分钟、较长资源probe/pilot30分钟，job集合有不同类别时按最短必要检查间隔，每job保留类别。无任务等待时停止，不建立agent heartbeat。

完成/失败/停滞只恢复本executor继续下一项或有界诊断，observer不机械重提。需要替换时先保留证据、确认旧job终态/取消和卡数释放；取消仅限本B任务。工具查询失败为unknown，不等同云任务失败；真实进度记录阶段/已完成step与tokens，不能仅以RUNNING称有效训练。

最终交付 `GATE_B_FINAL_AUDIT`：实际代码包/配置与模型来源，训练范围/参数和cache/梯度/重载证据，CPU格式及尺度诊断，18pilot完整表和选择结果，共同s_ref、选定LR/beta，真实GPU/显存/吞吐/GPUh和C成本建议，远端checkpoint可加载、终态资源释放与限制。发送唯一终态到planning `01a1a694-bf18-72c1-b457-800c1c80cf38` 并确认送达；executor不自行PASS，不进入C，不读取GPQA outcome。正常进展无须例行发planning。
