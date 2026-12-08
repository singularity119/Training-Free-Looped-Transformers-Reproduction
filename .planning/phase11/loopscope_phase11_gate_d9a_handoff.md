# Gate D-9-A — 灵境 D8 复现准备

COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
EXECUTOR_THREAD=01a15da2-67ed-73f3-90ec-a2f5fb90511e
EXECUTOR_HOST=local
CANONICAL_TITLE=Gate D-9-A-第11阶段-LoopScope-灵境复现准备
PLANNING_THREAD=01a15d9c-ee8b-7502-97b2-a40f732e00f5
PLANNING_HOST=local

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取 skill 及 references/protocol.md。仅 exact executor 负责本 Gate；问题和普通操作权限向 planning 报告，终态为唯一 GATE_D9A_FINAL_AUDIT 或真正 BLOCK，必须保留可见投递确认；否则输出 TERMINAL_DELIVERY_UNCONFIRMED。用户显式调用该协议，按协议授权 executor 向上述 planning 沟通本 Gate。不得跨 Gate；subagent 最多三个，仅窄范围本地检查，不拥有调度、Git 整合或终态权限。

## 目标与准入

2026-10-21最新存储覆盖：用户指定项目资产根 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/ 。将本Gate新数据发布、code bundle、计划、回执、日志及运行输出统一置于此根下独立phase11/d9用途与fresh尝试路径，覆盖下文users/557030/loopscope候选根。当前Jindo挂载映射若确认不变，对应 /jindofs_temp/users/557030/tflt/；必须同步配置、导出器默认、bootstrap/plan/registry、source URI、runbook及回执，不能只改说明。模型users/270228/huggingface/Qwen仍只读，不复制。若旧根已发布数据，保留证据，必要本Gate对象可发布到新根并直接回读核验，禁止盲删旧根/覆盖历史。只重新验证受路径变化影响的打包及输入引用，不扩大修复矩阵。

2026-10-21最新连续执行授权：用户要求数据放OSS、代码修好后用h20_agi_large的8卡提交，先预检，通过后直接全量。D9A完成修复及数据发布后立即回传planning验收；planning PASS后新独立D9B接手预检和三组1344全量，无需再次问提交许可。D9A不跨Gate提交。灵境预检按用户此次平台明确授权使用合法短任务入口，包含启动总<30min，保持同代码/镜像/模型/runtime关键路径及32768容量核验，不要求伪造Slurm debug分区。其余模型身份、样本/seed/评分冻结与保护不变。

2026-10-21用户追加明确要求：将GPQA预先解压放OSS便于复用。D9A获准一次性下载原固定作者归档、用公开发行密码解压并投影原五字段，上传到独立fresh OSS inputs/source前缀，核验448/schema/原行序后供后续构建器直接读取；不再让每个推理启动都联网解压。为落实该请求，允许本机临时目录中短暂处理此约2.4MB归档及解压CSV，覆盖此前禁止本地完整题集下载仅此一次准备例外。禁止打印题目/答案、纳入Git或代码bundle；只在OSS上传并直接回读成功后删除本次自有本地临时题集，失败保留位置与错误但不泄露内容。源CSV含答案角色，放source/sealed独立路径；无gold推理pool和sealed gold分开，worker不得读取原五字段CSV或gold。使用用户已授权sampool桶下本Gate users/557030/loopscope fresh root，不覆盖旧对象或改ACL，不创建公开链接、不做计算任务提交。模型tokenizer尚未准入时先交付已解压原源CSV及聚合回执，token化pool后续云端构建；不为此下载模型Mac。用实际row count、字段、来源commit和直接回读比较验证，不新增digest。将运行输入接到已发布固定对象，发布完成后后续只读复用。

2026-10-21最新资源恢复：用户通知 h20_agi_large 有8k可用，按8卡H20解释。quota_project=h20_agi_large，总卡数8，覆盖下文16卡及等待用户可用卡通知。请将提交候选/分片及路由测试调整为当前8卡（若保持16逻辑分片可由8worker分配完成，不能丢半数或改变seed），三组1344不变。D9A仍只准备不提交；结束后planning验收并按已授权范围派发独立D9B，checkpoint与平台预检准入仍须闭合。不得将用户额度消息写成平台实时核验或任务提交成功。

2026-10-21数据来源最新覆盖：用户确认允许像原实验一样从GitHub获取GPQA，撤销“仅国内HF镜像”这一传输限制。优先作者 idavidrein/gpqa 固定commit 56686c06f5e19865c153de0fdb11be3890014df7 的 dataset.zip/member dataset/gpqa_main.csv，与原source_binding一致；不改Main448、原CSV顺序、字段或单个random.Random(20261008)顺序shuffle。允许准备并检查该固定公开来源的下载路径和原producer接入，实际题集仍只放授权云端，不下载完整题集Mac；无卡期间不提交CPU/GPU任务。直接使用同一固定作者归档后，不再把HF副本逐题等同性作为此路线的准入条件；仍须实际读取时验证Main448及原schema/构建规则。OSS权重revision待核和用户计算暂停均不变。下文镜像唯一来源限制为历史，被本条覆盖。

2026-10-21用户最新覆盖：目前没有空余额度组，先把提交项目代码准备好，有可用卡由用户通知。继续最小启动/存储适配、提交配置模板、定向测试和可复用运行包准备；停止资源/额度轮询和无关页面浏览。禁止任何CPU/GPU计算提交包括预检，不创建额度监控。完成准备后等待用户恢复；本文件下文“PASS后继续D9B”现在受此显式暂停约束，不得自动派发或提交。模型/数据来源未闭合应明确列为运行准入项，不能伪装已核实，但继续所有不依赖它们的代码工作。

用户要求在灵境重新尝试 D8，checkpoint 从 oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/ 查找；测试集仅国内 HF 镜像获取，且明确要求与原来一致的 GPQA。用户指定 H20 16 卡，不限定单卡显存。历史 D8 保持 PASS_CLOSED；这是新复现序列 D-9，D7 不变。

本 Gate 完成 checkpoint、原 GPQA 身份与渲染、运行包及灵境资源/部署准备，不提交 GPU/CPU 计算任务。后续 D-9-B 为最小真实预检、三组正式采集与评分；仅在本 Gate planning PASS、数据/模型一致性及平台预检规则闭合后由新独立 executor 执行。用户的复现指令为通过准入后继续 D-9-B 的任务授权，不需重复询问是否继续；若科学身份或必须的外部权限无法闭合才升级。

## 科学冻结

复用旧 D8 handoff 的科学、评分和统计小节，以及 gate_d8_replacement_execution.json 的已完成模型绑定；不继承旧 executor/Slurm/下载代理权限。

- Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c 及对应 tokenizer，enable_thinking=True。不能替换 Base、Instruct-2507 或 Thinking-2507。OSS 列目录/metadata/config/tokenizer/index 证明具体来源；仅同名目录不能证明 revision。缺来源时向 planning 报告，不静默当成原 checkpoint。
- 原 GPQA Main 全448题；原作者发布身份与顺序见 loopscope_phase11_gpqa_source_binding.md，input seed20261008。此次国内镜像是传输限制，不授权换题、改顺序、重新打乱或使用 Diamond。镜像 snapshot 必须明确 revision；核对原 question/四选项、canonical index 及选项顺序。先查仓库可读输入契约/投影逻辑及既有 metadata；不能以448条总数证明等同。若 Git 汇总不足以核对，明确最小缺失的原 identity/输入映射材料并报告 planning；不得擅自访问 HPC2、改用 GitHub 下载或把未核对数据投入正式运行。原题/gold 不打印进对话。
- Native、current_t K2 λ0.5、fixed_t0 K3 λ0.9，各448，合计1344；单次采样。inclusive15:18，alpha1 beta0 block damped_euler，cachefirst/decodefull，rank1 FP32 exact reduced SVD，prefill冻结方向、decode复用。无新增对照臂、lambda、窗口、第二seed。
- BF16 batch1，max_new_tokens32768，temperature0.6/top_p0.95/top_k20/min_p0/repetition1；seed20261018+原canonical_index。原生thinking模板、0-shot、原CoT题面和Final answer指令；不添加system，不改变EOS或RoPE。
- 原 S2 只作用于首个生成 </think> 后 final 区间；未闭合/无匹配/冲突计错，所有448为分母；全部1344 raw及预测闭合后才统一gold评分。隔离构建器可接触源数据正确答案角色来重建冻结选项并封存gold，推理输入不得包含角色/解释。历史已见题集如实标记探索性，不能称全程从未看gold。
- 两项对Native exact McNemar及Holm；bootstrap10000 seed20261018。报告格式/终止/长度/成本诊断。不把平台变化、checkpoint或thinking因果混在一起；不要求复现有利结果。

## 操作边界

repo=/Users/singularity/Desktop/tflt，branch=loopscope，准备起点26b67c9ba497fb8661a6a044d41fee5b23153ebd。写入前核验status/branch/HEAD/toplevel及固定基点祖先。现有control未提交改动为本planning接续记录，保留。允许本 Gate 最小独立 launcher/config、定向测试、docs runbook、.planning/phase11/gate_d9*；保护wrapper.py/strategies.py/cache.py/config.py、历史工件和默认行为。复用已有 D8 producer，不能转成不支持 hook 的 vLLM/TP 实现。需改变受保护核心或冻结数值路径先报告。

允许只读检查本机现有灵境/OSS CLI、已授权账号可见的任务配置/镜像/额度、相关成功运行包；实际调用按 lingjing-h20-eval、quake-train skills。不打印凭据，不改全局配置，不猜身份、需求ID、额度组。使用阿里代码平台时先读 /Users/singularity/.config/alibaba-code/README.md 并 alicode-api whoami。Git仅当前仓库本 Gate 自有内容正常commit；本Gate不push其他仓库、不改平台权限、不改remote。不继承其他项目的代码写入权限。

checkpoint 根只读。可用已配置官方 OSS CLI 列举/读取小型metadata，禁止模型下载Mac。数据仅 hf-mirror.com 对应固定snapshot，不发送用户HF token到第三方镜像，不绕过访问限制。模型、题集及完整raw仅在后续已授权云端路径；本地只存代码/元数据/聚合。准备明确的fresh OSS输出前缀和bundle配置，但本Gate不上传模型/题集、不提交计算。优先复用已存在通用部署入口+独立运行包；若必须写其他repo，提供最小具体路径/理由由planning决定。

资源计划为总16 H20；可选择用户合法可用96G/141G等实际规格，需核验额度/镜像/总卡数语义。不假定HPC的max8A800/8CPU限制适用于灵境。提交前准备平台<30min同关键路径预检方案；明确灵境是否存在debug资源入口。若无debug分区，报告平台映射及最小短任务方案，不能假称经过HPC debug或自行绕过约定。正式显存须覆盖32768上尾形态并留约20%余量，旧D8 packing2仅1.09%余量不能复用为准入。先一worker/GPU测量，增加packing只能基于代表性证据；不为显存改batch/长度。

## Agility budget 与验收

### 原输入映射只读补充（2026-10-21）

executor报告Git仅有聚合、缺原逐题顺序映射。planning授予最小只读HPC2来源核对权限，覆盖上文“不自行访问HPC2”仅此一处：实际读取本机 hpc2-hkustgz-ssh skill，使用已有合法配置、严格host-key检查与有界连接，不修VPN/代理/信任，不写远端、不运行模型/调度、不接管D7/D8。只读 gate_d8_replacement_execution.json 所指 formal_pool 及直接关联的原输入构建metadata，核对gold-free identity/source_index/question/choices及原选项顺序；必要时在内存比较，禁止打印原题/gold或下载Mac完整数据。参考材料不是本次数据获取替代；新测试集仍只能从国内HF镜像获取。若当前网络无法连接，保留具体错误并继续其他准备，不反复重试连接。镜像API403时可检查公开文档支持的固定revision文件下载入口，禁止发送token、规避访问控制或静默改来源。对齐无法闭合仍不得进入正式实验。

最小增量是灵境启动/存储适配及镜像输入绑定。定向检查模板、seed、S2区间、分片并集和launcher；验证命令及exit写入交付。git diff --check 必须通过；运行与变更相关的现有无torch单测，必要新增正常路径测试，不重复全套历史审计。无需本地模型forward，不写泛化平台或digest层。

交付一份准备回执：exact OSS checkpoint及revision依据、镜像snapshot与原448身份/顺序对齐依据或明确缺口、真实灵境身份/额度/镜像/部署入口与候选16H20规格、最小预检及预计成本、正式分片/合并/评分方案、定向测试、代码版本和fresh输出根。planning仅检查模型身份、数据对齐、可执行部署三项决定性证据；缺科学一致性不可PASS。不要求已跑GPU。

低风险本Gate工程修复可继续，保留失败原因；不改科学、不做破坏性操作。普通验收修复最多一轮打包。无作业则不建monitor。D-9-B将由自身唯一heartbeat按smoke10min/full60min观察真实job，终态暂停并唤醒exact executor再回传planning；本Gate只准备该路由设计。完成发送 GATE_D9A_FINAL_AUDIT，申请PASS；不自行进入D-9-B。
