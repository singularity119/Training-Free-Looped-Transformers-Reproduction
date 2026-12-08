# Phase 13：SFA 首轮，K2 双策略

规划线程 01a19b71-a6dc-7bb1-aaba-c3e385861a4c；唯一采集执行 01a1eca5-85ba-7e20-8ed3-2d302d61845b；结果解析 01a1c16f-eb6b-7c53-80a6-afa475e7ba74。按照 [$research-gate-orchestrator](/Users/huangxutao/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；本机安装为 /Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md，同时读 references/protocol.md。正式提交集中在采集线程。仅写本轮新目录；不改历史回执或成绩，不推进13-2。

## 2026-11-18 用户明确资源选择

用户在结果解析线程直接指定：本轮使用`a100_agi_large_16`，总计16张A100。此为本轮明确资源授权，替代此前未定资源状态；不沿用`a100_agi_large_32`或扩大卡数。正式提交仍集中在唯一采集线程`01a1eca5-85ba-7e20-8ed3-2d302d61845b`，解析线程不提交或重推。具体单机/多机规格按平台可用规格落实，保持总卡数16及上述quota。

## 冻结科学方案

阶段13原 Qwen3-4B-Instruct-2507 权重、原block 窗口15–18（闭区间）、K2、cache=first、decode=full、greedy、原prompt与8192生成上限。两种时序各8组：m=1,2 × λ=0.1,0.5,0.9,1.0；GPQA Main 448×16=7168，MMLU-Pro 1203×16=19248，LogiQA 2.0 256×16=4096，BBH四子任务各64、总256×16=4096，合计34608个唯一 bench/题/配置。固定题ID、顺序、选项、模板和投影，与阶段13冻结输入对照。无需新增历史基线。

运行时 direction_estimator 默认svd、可选sfa_power；独立 manifest/入口，不扩大旧18组的白名单。复用 Phase11Runtime.schedule、_fit_native_direction 的有效行选择和_damp 的目标位置。用本题该步尚未衰减的 FP32 残差更新矩阵R；固定全局种子20261118及稳定bench和题ID派生独立生成器，归一化高斯q0，同题各组共享，不依赖分片、重试、进程hash或模型RNG；做 m 次 q←normalize(R.T@(R@q))，不显式建Gram或调SVD。方向拟合失败必须可定位题、步及原因，不静默回退SVD/随机方向，不把错误行当有效交付。全零或非有限采用明确可测试策略，报告异常计数。记录拟合次数、毫秒与设备/计时口径；端到端时间单列。

| policy | prefill t0 | prefill t1 | decode t0/t1 |
|---|---|---|---|
| fixed_t0 | 拟合 q0，不衰减 | 使用 q0，不再拟合 | 不衰减 / 用 q0 |
| current_t | 拟合 q0 后立即衰减 | 基于该步干预前 R1 拟合 q1 后立即衰减 | 用 q0 / 用 q1 |

投影 d'=d−λq(qᵀd)。prefill 只写最后有效token，decode只写当前token；零decode refit，换题清空。current_t 的R1受t0干预，不要求跨λ相同。λ=1 仅消去所选方向投影。

## 工程与交付顺序

1. 数值小矩阵、同题跨配置起点、独立RNG、退化矩阵和 λ=1；两策略 fit/use/位置/cache/题间清空及默认 SVD 回归。核四任务实际打包入口、token ID记录、禁诊断SVD、历史权重和题单。执行方维护自己的代码分支/隔离目录，不在共享脏checkout切换分支。
2. 确认本轮可用云资源与旧任务无冲突；保留同路径真模型最小预检证据，再用独立根采集，回执、模型加载、有生效干预的生成及完整覆盖分别记录。禁止以历史任务一次性多卡授权为本轮额外资源许可。失败保留原始证据，修复只补缺失key。记录全部64个格子的完整覆盖和原始回读落点。
3. 解析者可先核对历史源及准备脚本。收齐输出后唯一键及token序列校验，再按资产/memory/最终答案解析方式_v1.md：GPQA 8192/exact_final_line_v1；MMLU-Pro 原8192轨迹前2048生成token/exact_final_line_v1（核对历史tokenizer与解码）；LogiQA、BBH 8192/semantic_final_choice_v1。盲预测封存后关联gold。按单bench逐配置报C/W/U/N、ACC=C/N，U留分母。做同题m1↔m2及同m/λ的两策略配对、按Native/Loop K2/同policy同λ SVD差值；历史对照逐题核协议及ID。current_t .5核历史C2。λ=1无同强度SVD，记NA，不添组。两策略差含t0是否施加干预。按bench报取方向与端到端耗时，缺失不可倒推，事后最高仅探索性。
4. 规划轻量独立验收：分策略、分题集核覆盖，spot check公式、生效位置与证据，检查历史可比性、配对计数及ACC分母。结果存资产/报告/phase13/sfa_round1_20261118。需区分派发、平台受理、真实运行、回读、评分、规划验收；不以进程结束替代交付。
