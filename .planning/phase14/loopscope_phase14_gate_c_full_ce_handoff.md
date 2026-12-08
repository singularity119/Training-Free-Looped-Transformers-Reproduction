# Gate C合同与handoff：FULL CE全训练集1epoch

用户最新授权 FULL CE 短测。c3 CE 已 KILLED，c4 SP 继续。唯一 Gate C executor 01a1add5-e4f2-7382-8693-9e387dd3c802 可使用释放的16卡独立提交 FULL CE 训练短测。每卡8、16路DP、累积2、总batch256；FP32主权重与AdamW状态放在GPU，按执行方案在16张卡间分片，核实实际设备、分片、全局梯度裁剪、更新同步及计数。固定初始模型/训练数据和原CE配方，用自然样本与4352压力形状完整测量显存、OOM、完整更新耗时、有效监督tokens/s和跨卡利用率。分别记录稳定计时窗口与星云P2平台近3小时指标及起止时间；短测用于判断是否有希望超过50%，平台窗口达标须以平台实际观测为准。星云LoopScope项目总申请≤32、单任务≤16，独立fresh产物，单一observer覆盖。短测结束回传结果后再决定正式CE重提，c3中断进度及checkpoint独立保留。

2026-11-06 用户最新授权：新增 16 卡用于 FULL SP，与 c3 FULL CE 并行。同一 C executor 01a1add5-e4f2-7382-8693-9e387dd3c802 唯一负责两项提交与验收交付。星云本项目非终态总申请≤32卡，单任务16卡。先核资源和去重后立即提交，独立 fresh root，保留正在运行的 CE。
FULL SP 使用 CE+β·SP，β=0.029157070459789915，s_ref=846.3500939524337。复用 b37 的可微谱项、分轮归一与选位，和 CE 同初始 OSS 模型、数据、顺序、seed、124619条1epoch、DP16/mb16/accum1/global256、LR1e-5、487步尾203、W15+cosine472。独立初始化模型与优化器，同一训练任务内先做满批与尾批的 SP 损失归约、保存重载预检，再 fresh 正式训练。后续训练入口添加rank0 tqdm。沿用原 dev1500、覆盖及最终 checkpoint 独立重载规则，唯一 C observer 同时跟踪两项，分别向 planning 回报受理及结果。本段覆盖旧的仅FULL CE与总上限16卡条款。

日期2026-11-06。按照 [research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill及references/protocol.md。训练提交使用nebula-train，监控用script-task-monitor。planning exact=01a1a694-bf18-72c1-b457-800c1c80cf38；executor=01a1add5-e4f2-7382-8693-9e387dd3c802（host=local，Astra/low），exact绑定已完成；收到绑定通知后直接执行。

## 目标和授权

B已PASS，见loopscope_phase14_gate_b_acceptance.md。用户已明确“全训练集1epoch”、先补FULL FROB/SP后“提交full ce全量训练”，已完成两对；不再次问同一授权。本C只FULL+CE，必须完成真实全量训练与可加载成品交付，不只准备。其他正式loss/LoRA/WINDOW及D/GPQA/gold/评分未授权，不等待其他四对beta。

仓库/可写分支 /Users/singularity/Desktop/tflt_digai/tflt / loopscope，基线HEAD014cb577e387fde976bf9b649d066f3577686c9b及现有Phase14 dirty；先核AGENTS/new_device_handoff与工作区，保留其他阶段dirty。可写Phase14旁路runtime、loader、launcher、config、针对性tests、runbook与.planning/phase14/gate_c；人类报告外层资产/报告/phase14/gate_c_*。不要改A成品或历史B包，不改protected旧路径，不推送或混提交其他工作。

## 冻结配方

- 模型为用户指定Phase13 OSS Qwen3-4B-Instruct-2507只读初始副本：oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/，revision继续UNVERIFIED_OSS_COPY；不是b32/36/37训练产物。原tokenizer兼容/身份继承B，不重新下载变更。
- 数据A a5：oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z/，固定train_ids124619条、order1401、dev1500隔离、token/mask/模板不变。1epoch全部且每identity一次；监督tokens51704065、有效总tokens61776129以完整metadata脚本核对。完整数据/模型/原始token/逐题文本不经Mac，不让agent读题，所有统计输出仅聚合。
- FULL原参数全部训练，共享K2窗口15–18、Euler步长1/2、BF16、non-reentrant checkpoint、chunked CE64与B一致；loss仅CE、beta0。训练无past/cache，与已验证路径一致。CPU FP32 master/AdamW，betas(.9,.999)、eps1e-8、weight_decay0、clip1，保持B实际实现，seed1401。不得静默换GPU优化器/精度/模型来源。
- 星云16路DP×每rank最大mb16×accum1，完整global256。487次optimizer updates，末批203条，允许rank末批12/13条，无drop/重复填充。loss按当次全局有效监督token总分母归一，rank参与通信一致；全局梯度归约/clip/Adam/scheduler每完整update一次。不得把8192专用loader当成全量。
- LR峰值1e-5，T487，W=max(1,ceil(.03T))=15，沿B lr_sequence语义（前15步0到peak，余472步cosine至0），保存实际487值和每步LR。正式fresh初始模型/optimizer/scheduler，不从短pilot续训，不复用32步日程。
- 保存完整最终checkpoint、配置/词表及可重载metadata，实际最后训练步计数必须闭合。可做有界恢复checkpoint以减少平台中断损失；若从训练中间精确恢复必须连optimizer/master/scheduler、数据游标/RNG与原路径一起恢复并记证据，缺项不能冒称exact resume。不得从失效partial挑选最优或静默重放成员。

## 资源与动作

星云仅训练任务，本LoopScope项目星云所有未终态申请合计≤16（运行/排队/受理不明/取消未确认均计），单任务16；无关项目只在exact receipt/输出归属证据明确时排除，不操作别项目任务。灵境任务不计入此星云额度。重CPU辅助若必要用灵境CPU32/128GiB，既有A/B数据直接复用，不重做整库。B所有任务已终态，仍提交前核身份/同名去重/实际资源；使用合法星云队列及已验证NVIDIA环境，原2worker×8L20Z可复用，实际节点/卡数/内存记录清楚。

允许依赖/启动/尾batch/data读取/保存的最小工程适配、针对性验证与fresh工程重试；失败保留，原模型/数据只读，新训练成品按目的进入phase14 train/gate_c fresh根，不覆盖旧结果。只读网络及既有CLI在该范围获权；不创建新权限/白名单，不自动取消别人的作业。低风险修复直接推进，无需逐步确认。

## 最小验证与先提交原则

1. 复用B已有运行时、分布式归约、FULL长样本容量、低LR与保存重载证据，不重复广泛扫描/全套测试。最小实现为通用全train成员loader+尾203的collective/计数+487日程，以及正式入口。
2. 针对性合成不等token归约、487步及尾203唯一覆盖检查；必要云端同入口短训练预检覆盖满256和末203的真实更新、保存/重载，fresh初始化，不将该工程重复样本计入正式训练。估计计算<30分钟，以星云既有训练预检方式完成（HPC debug规则不转投HPC）；可在同个16卡训练作业内先预检并fresh reset后正式训练，明确隔离模型/optimizer/RNG与产物。检查通过就自动转正式，不等待planning再次批准。若不能安全同job隔离则短预检终态后fresh正式提交。
3. 优先真实提交，受理就回job及资源/配置；非阻塞文档在受理后补。初始/末态全dev1500 token-weighted CE及原字段诊断是训练验证，不作GPQA或机制结论；无必要不加中途dev选checkpoint或调LR。
4. 完成后直接验证124619唯一训练成员/51704065监督tokens/61776129有效tokens、487更新/末203、有限loss/梯度及rank同步、最终checkpoint fresh进程重载、dev完整与写入持久化。fresh重载采用已知小型合成输入即可，不要求新大评测。固定最终epoch产物，不挑dev最优训练时点。

Agility budget：只做全量/尾batch/日程这一最小增量及一次同入口训练预检。已通过的B证据不重复，真实任务准入优先。错误与不确定如实报，不因可低风险修的单attempt失败直接Gate BLOCK。不得为了额外图表/泛化框架拖延正式训练。

## 监控、终态和验收

独立C唯一纯脚本observer，正式任务受理即覆盖排队，正常静默，每60分钟查询（短preflight按10分钟）；终态自动唤醒exact C executor继续验证/恢复，不由planning轮询。固定exact任务与run根，查询错误不当失败/释放，任何用户暂停立即生效。B observer已关闭，不复用B执行身份。预估正式训练约6h为5步SP吞吐代理，非CE时长承诺，记录实耗及CPU optimizer瓶颈，不为利用率自动改科学。

完成发送唯一GATE_C_FINAL_AUDIT到planning01a1a694-bf18-72c1-b457-800c1c80cf38并确认工具送达，含实际package、命令/测试/exit、配置/job/覆盖/epoch产物/重载/dev/成本/限制；仅本地final不算送达。无法继续且确需新科学/权限选择才BLOCK，普通工程继续同Gate。planning轻量验收1–3项关键证据，阶段综合审计另行；C完成即停，不自动进入D或其他训练组。
