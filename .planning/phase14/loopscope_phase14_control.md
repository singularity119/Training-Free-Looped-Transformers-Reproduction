# LoopScope 第 14 阶段控制

## 2026-11-08 当前授权

用户授权三个已完成全量训练的最终 checkpoint 进行 GPQA，并明确新建独立执行聊天直接执行，本阶段 executor 指定 gpt-6-astra / low。

- 当前 Gate D，AUTHORIZED_EXECUTOR=01a1b6d8-48ac-7261-b455-1f4170cbb7b4，host=local。
- 标题 第14阶段-Gate D-LoopScope-GPQA三版评测，模型 gpt-6-astra，thinking low。
- handoff 为 loopscope_phase14_gate_d_gpqa_handoff.md，覆盖下方历史 C 授权与 D 锁定字段。
- 仅 CE/SP/FROB 最终487步模型，各GPQA Main448，共1344次新生成，必要预检后自动正式，覆盖封存后自动脚本评分。
- 用户最新指定灵境每个评测任务8张A100，额度组a100_agi_large_32，CE/SP/FROB各独立任务、可并行合计24卡；纯脚本唯一observer由D executor负责。具体输入、输出、运行和修复权限见handoff。
- C三份最终产物已由planning独立回读result/reload，均124619唯一成员、487更新及fresh reload误差0，满足此次三模型评测输入准入。九组完整矩阵尚未执行，不作全矩阵完成声明。

## 历史授权记录


用户最新授权 FULL CE 短测。c3 CE 已 KILLED，c4 SP 继续。唯一 Gate C executor 01a1add5-e4f2-7382-8693-9e387dd3c802 可使用释放的16卡独立提交 FULL CE 训练短测。每卡8、16路DP、累积2、总batch256；FP32主权重与AdamW状态放在GPU，按执行方案在16张卡间分片，核实实际设备、分片、全局梯度裁剪、更新同步及计数。固定初始模型/训练数据和原CE配方，用自然样本与4352压力形状完整测量显存、OOM、完整更新耗时、有效监督tokens/s和跨卡利用率。分别记录稳定计时窗口与星云P2平台近3小时指标及起止时间；短测用于判断是否有希望超过50%，平台窗口达标须以平台实际观测为准。星云LoopScope项目总申请≤32、单任务≤16，独立fresh产物，单一observer覆盖。短测结束回传结果后再决定正式CE重提，c3中断进度及checkpoint独立保留。

2026-11-06 用户最新授权：新增 16 卡用于 FULL SP，与 c3 FULL CE 并行。同一 C executor 01a1add5-e4f2-7382-8693-9e387dd3c802 唯一负责两项提交与验收交付。星云本项目非终态总申请≤32卡，单任务16卡。先核资源和去重后立即提交，独立 fresh root，保留正在运行的 CE。
FULL SP 使用 CE+β·SP，β=0.029157070459789915，s_ref=846.3500939524337。复用 b37 的可微谱项、分轮归一与选位，和 CE 同初始 OSS 模型、数据、顺序、seed、124619条1epoch、DP16/mb16/accum1/global256、LR1e-5、487步尾203、W15+cosine472。独立初始化模型与优化器，同一训练任务内先做满批与尾批的 SP 损失归约、保存重载预检，再 fresh 正式训练。后续训练入口添加rank0 tqdm。沿用原 dev1500、覆盖及最终 checkpoint 独立重载规则，唯一 C observer 同时跟踪两项，分别向 planning 回报受理及结果。本段覆盖旧的仅FULL CE与总上限16卡条款。

2026-11-06最新：Gate B已由planning验收PASS，见loopscope_phase14_gate_b_acceptance.md；B执行权限关闭。当前转C仅FULL CE全train124619条1epoch，独立executor绑定见下方字段，C handoff为loopscope_phase14_gate_c_full_ce_handoff.md。旧暂停/条件恢复/补充授权仅历史，不再触发B。

2026-11-06最新条件恢复：planning直接核对用户消息01a1ad17-54a3-7e21-9576-cf60d451e3c4要求脚本监控expr_13652_Qwen3VL8B_shortv1_sft_native42_r5_20261106024510，结束后继续本项目；随后消息01a1ad17-fbed-7691-9695-8e1a2e7e4918明确失败/停止也继续。executor定位task01a1ad07895ecd83d112355445a986bd，须确认exact名称/ID绑定。恢复条件为该任务已确认终态（成功、失败或用户停止均可）且不再占用资源；查询错误/unknown/取消未确认不触发。唯一B脚本observer只读观察外部依赖，不停止/修改/重提外部任务。触发后唤醒exact B executor核星云LoopScope非终态GPU准入≤16，fresh接续中断FULL FROB两档→FULL SP两档→B交付验收→独立C FULL CE全train124619/1epoch，不需新许可。不恢复旧b35为成功证据，不改参数/预算，等待期间不提交新GPU任务。此条覆盖先前无条件暂停及成功才恢复的解释。

2026-11-06最新用户暂停（最高优先级）：planning已核对executor用户消息01a1ad01-c6bc-7ff3-a825-445042800b8f“我要暂停一下本项目的用卡，之后再告诉你重提”，及01a1ad02-04a9-7892-8529-ca5fa05fa709“我已经手动停止”。暂停本项目所有新GPU提交、重提和自动GPU接续；FULL SP及C FULL CE虽有历史授权，暂停期间均不得提交，须用户明确恢复。当前b35由executor只读确认用户手停终态、关闭observer并保存partial证据，不重复发送停止命令、不自动恢复。此前模型/数据/参数决定保留，暂停不是Gate失败或PASS。不修改其他项目任务。

2026-11-05最新平台口径（已直接核对executor用户原话）：用户消息01a1aa7c-3fec-7863-b9a0-1937368fdfa8“重cpu使用灵境”，紧接01a1aa7c-739f-7e40-b253-623d73171b0e“星云只提交训练任务”。因此星云仅提交训练任务（含本次真实forward/backward/optimizer的分布式训练预检和LR短训练），星云全部非终态GPU申请合计≤16；重CPU辅助数据处理在灵境，沿用CPU32/128GiB边界。纯数据处理或独立非训练任务不提交星云。Phase13灵境GPU不计入星云额度、不构成等待依赖。此条覆盖此前“Phase14全部云任务/重CPU也使用星云”的过宽解释。已完成数据/统计成品直接复用，训练batch32×16×1=512、LR验证范围与C/D边界不变。


更新日期：2026-11-06（Asia/Shanghai）。本文件是 Phase 14 当前规划身份、执行配置和授权状态的唯一可变入口。

## 当前状态

```text
PHASE=14
STATE=GATE_C_AUTHORIZED
PLANNING_THREAD=01a1a694-bf18-72c1-b457-800c1c80cf38
PLANNING_TITLE=第14阶段-规划-LoopScope
CURRENT_PLANNED_GATE=C
ACTIVE_GATE=C
AUTHORIZED_EXECUTOR=01a1add5-e4f2-7382-8693-9e387dd3c802
COMPLETED_EXECUTOR=01a1a6b2-475f-7731-a005-b285732e5e9d
EXECUTOR_TITLE=第14阶段-Gate C-LoopScope-FULL-CE全量训练
EXECUTOR_MODEL=gpt-6-astra
EXECUTOR_THINKING=low
PHASE_CONTINUATION_AUTHORIZED=C_FULL_CE_AND_SP_ONLY
GPU_SUBMISSION_AUTHORIZED=C_AFTER_EXACT_BINDING_AND_PREFLIGHT
GPU_RESUME_REQUIRES=SATISFIED_HISTORICAL
GPU_RESUME_TASK=01a1ad07895ecd83d112355445a986bd
GPU_RESUME_SUCCESS_REQUIRED=no
ACTIVE_RUN=none
ACTIVE_MODEL_TASK=none
ACTIVE_JOB=none
ACCEPTED_RUN=a5_jinja_20261104T165600Z
ACCEPTED_MODEL_TASK=5026873
ACCEPTED_JOB=4452343
ACCEPTED_JOB_STATUS=COMPLETED
CURRENT_REQUESTED_CPU=SEE_EXECUTOR_RESOURCE_LEDGER
GATE_A_DECISION=PASS
GATE_B_STATUS=PASS
GATE_B_DECISION=PASS
GATE_B_EXECUTOR_CLOSED=01a1a7c4-080e-7c33-be71-085adfff602d
GATE_B_GPU_PLATFORM=NEBULA
GATE_B_HEAVY_CPU_PLATFORM=LINGJING
MODEL_SOURCE=USER_DESIGNATED_PHASE13_OSS
MODEL_REVISION=UNVERIFIED_OSS_COPY
MODEL_OSS=oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/
CURRENT_REQUESTED_GPU=SEE_EXECUTOR_RESOURCE_LEDGER
RESOURCE_LEDGER=.planning/phase14/gate_b/monitor/active.json
PHASE14_CLOUD_PLATFORM=NEBULA_TRAINING_ONLY_LINGJING_HEAVY_CPU
EXCLUDED_FROM_GPU_CAP=LINGJING
GPU_PER_TASK_LIMIT=16
GPU_LIMIT_SCOPE=NEBULA_PROJECT_ALL_NONTERMINAL_REQUESTS
GPUH_LIMIT=NOT_SEPARATELY_SPECIFIED
AUTHORIZED_PILOTS=18_X_1M_SUPERVISED_TOKENS_PLUS_LAST_SAMPLE_OVERSHOOT
LEGACY_PILOT_EXIT=17_COMPLETE_PLUS_1_USER_CLOSED_PARTIAL
FULL_FROB_BETA2_RECOVERY=OLD_B18_NOT_RESTARTED
NEW_FULL_FROB_COMPARISON=AUTHORIZED_DP16_MB16_GLOBAL256_LR1E5_TWO_BETAS
FULL_FROB_SUPPLEMENT=loopscope_phase14_gate_b_full_frob_supplement_4.md
FULL_FROB_TWO_CANDIDATE_SELECTION=NEW_CURRENT_CONFIG_COMPARISON_PENDING
PILOT_EFFECTIVE_BATCH=32
FORMAL_GPU_TARGET=16
FORMAL_GLOBAL_BATCH=LORA_WINDOW_512_FULL_256_USER_SELECTED
DISTRIBUTED_MICROBATCH_PER_RANK=LORA_WINDOW_32_FULL_16
DISTRIBUTED_ACCUMULATION=1
FULL_CURRENT_CONFIG=DP16_MB16_ACCUM1_GLOBAL256
FULL_PRIOR_MB16_ACCUM2_CONFIG=SUPERSEDED
FULL_OOM_FALLBACK_AUTHORIZED=yes
ADDITIONAL_ENGINEERING=THREE_SCOPES_16GPU_DISTRIBUTED_PREFLIGHT
DISTRIBUTED_SUPPLEMENT=loopscope_phase14_gate_b_distributed_supplement_3.md
DISTRIBUTED_SCOPE_ORDER=CURRENT_B27_LORA_THEN_FULL_THEN_WINDOW
CAPACITY_SUPPLEMENT=loopscope_phase14_gate_b_capacity_supplement_2.md
CAPACITY_ACCUMULATION=1
CAPACITY_ENGINEERING_BATCH=ACTUAL_MICROBATCH
CAPACITY_STOP=MEASURED_OOM_THEN_BOUNDED_BOUNDARY_REFINEMENT
CAPACITY_ALIGNMENT_GATE=SEPARATE_FROM_RESOURCE_MEASUREMENT
MULTIGPU_16_PROBE=AUTHORIZED
NEW_BATCH_LR_VALIDATION=AUTHORIZED_CE_3_SCOPES_X_2_LRS_SAME8192_SAMPLES
NEW_BATCH_LR_UPDATES=LORA_WINDOW_16_FULL_32
NEW_BATCH_LR_CANDIDATES=5e-6,1e-5
NEXT_INTERIM_EVENT=GATE_C_SUBMISSION_RECEIPT
FULL_SP_COMPARISON=AUTHORIZED_CURRENT_GLOBAL256_TWO_BETAS
FULL_SP_SUPPLEMENT=loopscope_phase14_gate_b_full_sp_supplement_5.md
GATE_C_USER_AUTHORIZATION=PARALLEL_FULL_CE_AND_FULL_SP_TRAIN124619_ONE_EPOCH
GATE_C_EXECUTOR=01a1add5-e4f2-7382-8693-9e387dd3c802
GATE_C_STATUS=AUTHORIZED
GATE_C_HANDOFF=loopscope_phase14_gate_c_full_ce_handoff.md
LAST_ATTEMPT_RUN=a4_progress_20261104T163500Z
LAST_ATTEMPT_MODEL_TASK=5026812
LAST_ATTEMPT_JOB=4452282
LAST_ATTEMPT_STATUS=FAILED
LAST_ATTEMPT_FAILURE=CHILD_BUILD_FAILED
CPU_TOTAL_LIMIT=32_AUXILIARY_CPU_ONLY
CPU_LIMIT_SCOPE=RUNNING_PLUS_QUEUED
GPU_TOTAL_LIMIT=32
```

用户在本线程明确指定：本线程作为第 14 阶段规划线程，使用 `research-gate-orchestrator`；本阶段执行线程使用 Astra / low。此配置覆盖 skill 的执行线程默认值，仅适用于 Phase 14；不改变规划线程配置或其他阶段既有绑定。后续创建本阶段独立 Gate 线程时显式传入 `model="gpt-6-astra"`、`thinking="low"`，不支持时报告而不静默替换。

## 2026-11-06 最新覆盖：FULL SP后直接接FULL CE正式训练

已核对用户消息01a1ace0-ae0d-7502-a5b2-9f34e805e6fc：当前FULL FROB后新增FULL SP两档，随后FULL CE全train124619条1epoch。见[补充5](loopscope_phase14_gate_b_full_sp_supplement_5.md)。B同executor立即按顺序执行新增两档，完成后交终态；planning验收B后绑定独立C继续已授权FULL CE，不等待LoRA/WINDOW其他四对，也不再问同一训练授权。C不得由B跨Gate执行，D及其余正式loss暂不派发。此处覆盖此前C loss范围未决和全阶段no-continuation表述，仅授权到C FULL CE。

## 2026-11-06 最新：补FULL FROB比较，正式训练预算确认

已直接核对用户要求FULL优先、全train124619条1epoch、先补FULL FROB比较（原消息01a1acd3-78d4-7202-9e1a-411520b38c20和01a1acd4-9275-7bf2-a815-5436b66ab180）。当前授权同一B executor按[补充4](loopscope_phase14_gate_b_full_frob_supplement_4.md)运行新FULL global256/LR1e-5下两档原beta、各8192样本32更新；旧b18不恢复，历史关闭不限制这次新明确授权。三scope新CE LR六项完成且均选1e-5，证据gate_b/final_distributed_lr_summary.json；只支持有限短程选择。其他五对SP/FROB仍为旧global32比较，未称在新batch验证；是否全部复核正在用户讨论，暂不扩展。正式全数据1epoch/FULL优先意图与预算已确认，C提交仍待B验收、loss范围冻结和独立executor绑定，不授权B越Gate。

## 2026-11-05 最新覆盖：16卡分布式预检和新batch学习率验证

用户随后在executor直接覆盖为“改为每卡16，总bs 256”（消息01a1aae9-a7b1-7fb3-8945-5a5560e88e0f，planning已核对）。FULL当前DP16×mb16×accum1=global256，取代旧accum2/global512；LoRA/WINDOW保持32/1/512。FULL先资源预检，自然7×256=1792条；LR继续相同前8192条、32次optimizer updates、warmup1+cosine31，两候选不变。保持样本/token预算，不强行匹配更新数。详见补充3，资源提交无需等待新许可。

用户最新在executor明确“后续优先推进全量训练组的预检”（原消息01a1aa9e-6656-7f71-8bbc-be9b29ffbbd8，planning已直接核对）。当前b27 LORA保持运行，终态核验及必要公共工程恢复后下一组优先FULL，再WINDOW；16×32/global512、星云总16卡、既有LR验证及C/D边界不变。

用户已明确每卡32、16卡总batch512，先测显存/吞吐并验证学习率，经验5e-6；随后将**本项目同时总GPU上限收紧为16卡**。按全部非终态申请计数，含其他阶段项目作业，旧32卡失效，16卡任务串行。授权同一B executor按 [分布式补充3](loopscope_phase14_gate_b_distributed_supplement_3.md) 直接实现并提交三范围预检，随后CE两候选5e-6/1e-5、每项共同8192样本/16更新的有限验证。此处覆盖下文历史256暂定、仅单卡与LR讨论未下发条款；原18pilot保持17完整+1用户关闭中断，不补跑FULL FROB beta2，C/D继续LOCKED。当前最长train样本4352已覆盖单卡容量，8192只是筛选上限，不据此前规划误述强制补测8192。实际GPU状态以executor项目资源核查与唯一账本为准。

## 2026-11-05 Gate B 授权与全局审计落实

最新原pilot范围收口：已直接核对executor中用户消息`01a1aa40-d0c4-7511-8136-ac6a015e1436`，其提供精确任务`01a1a921f2b70fe0817ee08f4442814d`的平台通知（3小时峰值GPU利用率11.7%、卡数加权平均8.1%，低于1卡50%规约阈值，缓冲期后自动终止），并明确“先推进新的容量扫描实验吧，这个不用重提”。据此关闭FULL FROB beta2的恢复/重提，不申请例外或白名单，不再等待手动停止意图确认。原因来源为用户提供的具名平台通知，不是OOM。B旧pilot出口改为17项完整结果加1项用户关闭的中断证据（executor报告39/75更新、546120监督tokens），不再要求为18/18补跑；不把中断项计作完整结果，也不能据此完成FULL FROB两候选选参。最终仍核对实际产物；目前未宣告B PASS。三条容量扫描是当前主线，新batch/LR只讨论、C/D不因此放行。详见`gate_b/full_pilot_platform_termination.md`。

最新纠偏：用户指出目的为先测单卡batch、据此制定16卡总bs，明确要求测显存占用上限、尽快下发获得不同单卡batch显存数据，并再次说明总bs初步256。planning已承认原固定工程batch32及把2%对齐诊断放在容量前置造成过度复杂化，已即时下发 [容量补充2](loopscope_phase14_gate_b_capacity_supplement_2.md)。当前accum=1、实际工程batch=mb，逐档至真实OOM后有限边界细化，不受32/暂定256/90%预测截断；保留数值诊断但与资源测量解耦，未闭合数值不能据资源结果宣告正式通过。先交逐档资源数据，原18pilot与学习率仅讨论边界保持。此段覆盖下方旧容量规则，不等待新的规划确认才执行。

后续顺序及最新执行边界：用户先要求“先把三条路线的单卡batch测出来，确定16卡正式训练的有效总batch后，再针对新batch做学习率验证”，随后提出参考管家聊天的历史batch256/lr5e-6经验，最后明确“先让执行线程做单卡 microbatch 和吞吐，学习率的事情我们讨论完再下发”。因此当前新增执行仍只有单卡测量；新batch/LR验证保持讨论中、未下发，不把历史5e-6直接冻结或加入新运行。三范围结果齐后executor一次非终态`GATE_B_MICROBATCH_RESULT`回planning，供确定正式共同总batch及讨论LR；不替代唯一B终态，不自行选择科学配方。原18个batch32 pilot按原包继续，C/D仍LOCKED。

用户最新在本planning明确：“正式时候是16卡，暂定总batch是256，能不能用单卡先验证三条实验路线单卡尽量提高显存使用的单卡batch”。已读executor原用户消息`01a1a9c3-54f2-76f0-9a86-6b69d1822589`（16卡）与`01a1a9c7-3a23-7273-a318-6d56041f4b9a`（batch256），以本planning后来的“暂定、先单卡”覆盖其冻结解释。现授权同一executor按 [单卡补充](loopscope_phase14_gate_b_single_gpu_microbatch_supplement.md) 测LORA/WINDOW/FULL的microbatch容量和吞吐；每任务1GPU，最多3个新增并行任务，总非终态申请仍≤32。保留原18个batch32 pilots，不追加选参、不默认LR乘8。正式16卡为资源目标、global256暂定；本次不下发16卡预检、batch256科学桥接或C/D。单卡证据不能代替分布式验收。

当前作业集合与申请数由executor唯一monitor账本管理；下文CPU32/GPU0、首个b1等为当时历史快照，不能用来推断当前资源。planning不接管或轮询现有pilot。B出口增加本补充的三范围资源表；正式batch、horizon和选参迁移边界在实测后统一明确。

最新模型来源覆盖：用户在B聊天要求“模型使用oss路径，找规划要”（消息 `01a1a7cf-9de6-73d0-ac22-9846b0403315`），随后在本planning直接明确“就用13阶段推理用的ckpt做训练”。因此固定顶部同一Phase13 OSS初始副本，实际HF revision继续标为UNVERIFIED_OSS_COPY，覆盖此前精确cdbee权重证明/下载准入；A tokenizer的cdbee身份不变，只做实际模型/词表兼容核查，不静默重做A。原模型只读，所有pilot从同一初始副本开始。来源定位证据为Phase11 `gate_d11_submission_20261022.json` 的model_provenance、Phase13 `gpqa_retest_20261104/full/20261104T094719Z_r3/plan_manifest.json` 的模型字段及 `readback/runtime_config.json`，不读取历史outcome。

B首个Nebula单L20Z预检 `01a1a7c9ca170fd4686191e04a7cbd77` 已由executor报告FAIL、GPU释放；规划回读b1/readback确认Torch2.6.0/CUDA12.8/Transformers4.57.1及1张L20Z，失败 `FIXED_REVISION_DOWNLOAD_FAILED:config.json`，尚未前后向，不是训练有效性结果。用户改用OSS后由同executor按fresh路径接续预检。灵境CPU格式任务task5027021/job4452491已受理，规划回读receipt及monitor落盘为NEW；当前申请CPU32/GPU0，唯一monitor覆盖该CPU任务。下载失败/有效工程进度/未完成模型预检分别记录，不据受理判PASS。

用户先明确“b使用灵境，同一时间32卡预算上限，每个任务最多16卡”，随后最新指令为“训练任务提交星云执行”。平台由最新指令覆盖：**B的GPU训练及GPU前后向/重载预检在Nebula星云，重CPU格式/数据统计仍在灵境，32/16卡上限不变。** 授权承接已说明的B实施、云端模型/数据读取、短GPU预检、资源测量及18个约1M监督token pilots；C/D和阶段自动连续推进未获权，不将并发32卡解释为累计32GPUh。

平台切换消息已先送exact B executor，其确认“当前没有提交或受理任何Gate B云GPU任务，也没有B CPU任务；资源占用为0”。因此没有旧B任务需迁移/重复占用。原灵境GPU提交范围立即失效；本handoff平台覆盖确认后继续同一executor的星云路径，科学与全局审计条款保持。

用户随后要求下发前读取 [全局研究统筹与论文主线讨论线程](codex://threads/01a1771a-25bc-7223-839a-a13dbf586cc3)。规划已先读其最新审计turn `01a1a6b5-eb58-7351-b1d9-273d229ae3a1`，再完成 [B合同](loopscope_phase14_gate_b_contract.md)：无past训练、分轮KV且同token同位置、non-reentrant checkpoint及全部有效logits检查；原绝对loss不改、补尺度/局部梯度诊断；灵境CPU格式统计及dev字段分项仅诊断；1M独立短schedule，正式训练重起；Holm只解释为本阶段预算去留。审计不要求偷偷扩组、改A或重开A。

上限为本B同时GPU≤32且单任务≤16；提交控制保守计入全部未终态/受理不明申请，避免排队同时启动越界，确认终态后释放。星云项目/queue、worker资源、MDL镜像/算法与数据访问由executor按当前权限核实，先最小真实预检再扩展；不能把灵境Jindo路径或镜像直接当作星云已验证。按nebula-train计算实际worker总卡数、保护可能回显的凭据；不继承Phase13配额/旧模型未核来源/跳预检例外。允许一个灵境CPU32/128GiB辅助格式统计任务，不继承A总CPU120并行权限。没有指定累计GPUh数值，工作量由既定有限开发约束并报告实测成本。

已创建新的Astra/low独立executor `01a1a7c4-080e-7c33-be71-085adfff602d`（host=local），set_thread_title对同一ID返回完整规范标题 `第14阶段-Gate B-LoopScope-Trainable-Preflight`；control与 [B handoff](loopscope_phase14_gate_b_handoff.md) 的exact绑定一致。完整handoff及绑定确认已通过send_message_to_thread投递，返回目标threadId且isError=false；executor已进入执行接续。创建/绑定不等于云任务受理，首个真实job由executor核验后另行登记。

## 2026-11-05 Gate A 验收：PASS（权限已关闭）

规划已收到唯一 `GATE_A_FINAL_AUDIT` 并完成原合同三项轻量验收，决定 **PASS**；详见 [验收决定](loopscope_phase14_gate_a_acceptance.md)。接受成品为a5，[task5026873](https://aispace.alibaba-inc.com/#/train/traintask/detail/5026873)/job4452343，COMPLETED，2026-11-05 01:06:02–01:11:01，fission21362683。实际cgroup 32CPU/128GiB/0GPU，24producer和24verifier分阶段串行；bootstrap277.87秒。

固定源1,253,230行，显式理化生126,410；目标reference损失44、内部重复246、Main448机械命中0，完整候选126,120。8,192视图126,119，train124,619/dev1,500；超长1条16,712tokens完整保留。32M规划候选前缀77,205条/32,000,636监督tokens/38,230,412总tokens，不是正式训练预算批准。

独立持久化回读VERIFIED，覆盖全部源identity及126,120条mask/结构，规范化重复、train/dev题干交集和Main448机械remaining均0；64条端点重分词一致。规划重新计算过滤/长度/split/token/预算守恒并核producer/verifier聚合一致。源和tokenizer身份闭合；a5未使用下载证据指针的已披露定位缺陷接受为非材料性，不要求返工，不改变原始a4文件引用。

成品OSS根 `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z/`；完整数据及逐行索引留远端。[执行报告](../../../资产/报告/phase14/gate_a_a5_jinja_20261104T165600Z/结果报告.md) 保留完整表和局限。无语义零污染、答案质量、等难或教材族隔离声明；本验收不扩展64条重分词证据。

完成事件已ack；monitor active=false，规划一次ps确认PID97803不存在，active账本为零作业/零申请CPU。Gate A executor责任和执行权限已关闭，聊天保持可见。A的历史handoff/操作补充仅保留授权沿革，不再提供重提或续跑权限；B的新授权只见顶部当前绑定，C正式预算尚未批准。

## a4→a5 工程恢复记录（已终态）

a4 的远端下载与全量inspect已有直接产物证据：规划回读 `a4_progress_20261104T163500Z/failure_readback/downloads_complete.json`、`download_progress.json` 和 `inspect.json`，Parquet完整发布1,878,947,811字节，inspect共1,253,230行，显式physics/chemistry/biology分别41,410/32,150/52,850行，`expected_count_differences={}`。这些是原始来源统计，尚非最终合格训练样本或数据成品验收。

a4随后在build阶段失败，`failure.json` 为 `ValueError / CHILD_BUILD_FAILED`；安全子进程错误为ImportError、尚未产生tokenizer_evidence。规划回读平台记录确认job4452282于00:40:03启动、00:54:03 FAILED，旧32CPU已释放。执行方以同版本transformers/tokenizers合成模板复现缺少Jinja2，并在加入 `jinja2==3.1.6` 后通过；该本地复现支持依赖诊断，云端修复效果由a5验证。详见 [diagnosis](gate_a/a4_progress_20261104T163500Z/failure_readback/diagnosis.md)。

a5在完整数据处理前加入真实tokenizer合成预检；复用a4成功发布的原始Parquet，按既有manifest的repo/revision/file及字节数核对后重新全量inspect，所有处理产物写fresh路径。固定数据/tokenizer、筛选和split合同不变，完整数据仍不经Mac。预检、inspect、build、独立verify最终均exit=0；Gate决定以顶部独立验收为准。

恢复期唯一monitor曾指向job4452343/PID97803，600秒观察；旧PID93604已退出，runtime_failure事件已ack。完成后的关闭状态以顶部为准，planning不增加轮询。

## 此前a3停止与a4下载修复边界

用户在执行聊天明确要求“直接中断重提吧”（消息 `01a1a763-6411-7ce1-873d-096417611bb6`），随后告知已手动停止旧任务。规划直接回读 `a3_metadata_20261104T142500Z/manual_stop_readback.json`：job4452040为STOPPED，结束于2026-11-05 00:31:02，旧32CPU已释放。这是用户主动停止，不记作平台失败；旧遥测不足以判断网络传输与Jindo阻塞，不能宣称旧任务已被证明卡死。用户同轮明确“只允许使用内置浏览器”（消息 `01a1a763-63cf-7da1-8040-76b33f710ff6`）；后续浏览器操作遵从该限制，不改用Chrome等其他浏览器。

下载改为云节点本地scratch后单独发布Jindo，30秒记录字节/平均速度/阶段；120秒无增长终止，单站1800秒上限，连接30秒、低速120秒保护，Jindo发布独立子进程300秒上限。过期下载/发布心跳按unknown告警。执行方已报告正常4096字节和模拟停滞测试通过；a4云端完整下载及发布结果现由上方实际产物闭合。原修复说明保留于 [repair_summary](gate_a/a4_progress_20261104T163500Z/repair_summary.md)。

## 2026-11-04 资源授权与此前尝试：总 CPU 上限120

最终口径已由用户再次明确选择：**运行＋排队合计不超过120核**。规划直接读取执行聊天回复 `01a1a6d0-79a8-71d1-a4ba-febae56ef4df`（问题两选一，回答为“运行＋排队合计不超过120核”）；该回复覆盖中间消息 `01a1a6cf-6d15-7731-bbad-2a6bb2f48192` 的“仅运行”表述。现有合计计数规则保持，不能改为运行和排队各120，也不能把排队排除。技能更新由用户直接要求的原执行聊天处理，planning只维护本阶段控制与授权。

此前a2失败attempt：[task5026483](https://aispace.alibaba-inc.com/#/train/traintask/detail/5026483)、job4451953，根 `gate_a/a2_cpu32_20261104T134000Z/`。规划回读failure_readback的平台/资源/失败记录：FAILED，21:49:01–21:52:02，fission21361463，实际32CPU/128GiB/0GPU；32CPU已释放。下载事件为官方两个tokenizer文件URLError/OSError errno99，镜像tokenizer.json成功11,422,654字节、tokenizer_config.json HTTP403。未进入inspect/build，不能解释成分词或CPU能力失败。13项tiny串并行验证保持，规划不重复测试。

此前按 [操作补充2](loopscope_phase14_gate_a_operational_supplement_2.md) 明确小型固定revision tokenizer/官方dataset metadata的本机脚本内存→fresh OSS中转；完整Parquet仅灵境CPU下载/处理。冻结tokenizer revision为 `cdbee75f17c01a7cc42f958dc650907174af0554`，dataset revision不变。a3的 `small_metadata_staging.json` 记录5个具名tokenizer文件共15,881,430字节经内存预置OSS，local_dataset_downloaded=false、local_files_saved=false；该记录自身不证明Parquet网络路径成功。该工程恢复已完成，原executor权限随A验收关闭。

monitor目录保留为 `a1_20261104T132500Z/monitor/`，旧身份/查询证据保留；当前已关闭，不据历史NEW记录推断当前运行。

首次a1 attempt：规划一次直接查询 `getTrainingJobInfo` 确认旧 job4451929 已 FAILED，start=2026-11-04 21:35:02、end=21:37:01、fission21361405；旧8CPU已释放，无需再取消。直接回读该attempt远端 `bootstrap/failure.json`，error_type=URLError、elapsed=56.2377秒；尚不能据此指定DNS/证书/代理等具体根因。执行方报告失败发生在下载、尚未inspect/build，依赖安装和挂载探针已完成；规划另直接回读 `bootstrap/resources.json` 核实际8CPU/24GiB/0GPU。失败attempt及其证据保留，执行方本地汇总在a1/failure_readback。

原executor曾按既有授权完成同Gate工程恢复与成品验证，未改数据科学合同。a1/a2/a4已FAILED、a3已由用户停止、a5已COMPLETED，当前申请总量0；历史重试授权现已关闭。

规划已直接核对执行聊天用户原文“可以使用更多cpu提高并发加快速度”“总cpu上限是120”（消息ID及操作细则见 [操作补充1](loopscope_phase14_gate_a_operational_supplement_1.md)）。总数包含本Gate全部排队/启动/运行/取消未确认与受理不明作业；旧job4451929的8CPU在终态确认前计入。允许更大标准CPU-only规格或并行作业，使用其经核实的配套内存，覆盖原16CPU/64GiB/单作业限制；0GPU、每作业执行上限6h、数据科学与信息边界不变。

此前允许在现场复查仍未启动时取消旧task5026459/job4451929并fresh替换；该job现已FAILED，A的取消/替换分支均已关闭。历史监控由当时executor负责，planning不接管调度或轮询。

此前具体放行的“保留旧CPU8＋新CPU32=40CPU”因旧任务失败而收敛为新CPU32，0GPU；所有A尝试独立留证，现均终态，A资源已释放。

## 2026-11-04 Gate A 数据准备历史授权（已关闭）

用户明确“先gate a数据准备”，据此曾授权本Gate的脚本实现、灵境CPU处理、远端持久化与验收；唯一executor为上方completed身份（host=local，Astra/low）。历史范围见 [Gate A handoff](loopscope_phase14_gate_a_handoff.md) 及补充1/2。此次授权范围已完成并关闭，不授权B或额外重跑。

数据合同第 2–3 节用于 A 的 v1 处理规则；1,500 dev/8,192 数据视图和约32M候选前缀供共同数据准备与成本统计，保留完整合格候选；没有批准正式训练 token/seed、GPU 或 B/C/D。阶段持续推进仍为 no。

交付确认：create_thread 返回上述真实 threadId/hostId，set_thread_title 对同一 ID 返回预期完整标题；send_message_to_thread 的绑定确认调用 `isError=false` 并返回目标 threadId。完整 handoff 已写入并送达，executor 已确认接续。

历史首次 attempt 身份：task/page **5026459**、job **4451929**，[任务链接](https://aispace.alibaba-inc.com/#/train/traintask/detail/5026459)。规划曾直接回读 `gate_a/a1_20261104T132500Z/receipt.json` 与 `submission.json`，确认 CPU-8 单节点、官方 quake 镜像、中文 `model_task_desc` 和 Phase14 fresh 入口；初始回执 NEW，已被顶部 FAILED 直接查询覆盖。`local_checks.json` 记录8项 tiny 合成测试通过，gold-free投影汇总为448唯一identity；这些不是真实数据成品验收。远端根为 `phase14/{gate_a,data}/a1_20261104T132500Z`。

历史a1监控核查曾确认job与双向线程路由、3600秒周期及PID66222；2026-11-04 21:28:27落盘NEW仅证明当时受理。该监控身份已被后续尝试替代，最终关闭状态及Gate PASS均见顶部，不再据此段判断当前运行。

## 规划背景与入口

2026-11-04 收到全局统筹聊天 `01a1771a-25bc-7223-839a-a13dbf586cc3` 转交的用户方向：三种训练范围×三种损失九组，共同 fresh Native；只用 MegaScience 的 GPQA 相近理化生，纯脚本且 agent 不读题，繁重 CPU 统一灵境。已形成可审阅阶段计划和当前 Gate 合同。

| 规范入口 | 职责 |
|---|---|
| [阶段计划](loopscope_phase14_plan.md) | A 数据 CPU → B 训练运行时/预检 → C 九组训练 → D Native 对比与去留；阶段终点 D |
| [数据与科学合同 v1](loopscope_phase14_contract_v1.md) | 已确定约束、九组矩阵、具体数据/损失/预算/评分提案及冻结时点 |
| [Gate A 合同](loopscope_phase14_gate_a_contract.md) / [历史 handoff](loopscope_phase14_gate_a_handoff.md) / [验收决定](loopscope_phase14_gate_a_acceptance.md) | 保留数据规则、历史授权与PASS证据；执行权限已关闭 |
| [Gate B 合同](loopscope_phase14_gate_b_contract.md) / [B handoff](loopscope_phase14_gate_b_handoff.md) | 当前训练运行时、全局审计落实、有限开发及资源授权 |

- Gate A 已PASS且执行关闭；B按顶部用户新授权绑定后执行；C/D仍`LOCKED`。
- 1 seed、32M 监督 tokens、1,500 dev、8,192 训练长度和统计继续标准均为规划提案；依据 A 汇总与 B 实测在正式训练前统一冻结，不称用户已批准数值。
- B平台与卡数上限见顶部；具体SKU/quota按当前核实，GPUh以预检估算和实耗交付。C资源另行冻结，不继承Phase13跳预检例外或任务控制权。第13阶段继续由其 [control](../phase13/loopscope_phase13_control.md) 管理。
- 已完成A数据成品验收；用户已另行授权B，范围止于B验收，不自动进入九组正式训练。

## 协作与文件归属

- 稳定项目规则：[AGENTS.md](../../AGENTS.md)；旧设备路径按 [接续说明](../../docs/new_device_handoff.md) 映射到当前 checkout。
- 协作协议：[/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md)。每个 Gate 使用独立用户可见线程，规划子代理仅承担有界规划或只读核查。
- 执行线程命名：`第14阶段-Gate <Gate>-LoopScope-<该Gate主题>`；exact thread ID 在本文件与 handoff 一致绑定后才生效。
- 执行方负责工程验证与实验，向本规划线程交付 `GATE_X_FINAL_AUDIT` 或真正无法继续时的 `BLOCK`，保留可见送达确认；规划方负责轻量验收与阶段末一次综合审计。
- 阶段专属 plan、contract、handoff 与补充授权均置于 `.planning/phase14/`。本次不改写历史阶段或长期政策。

## 初始化核对

本地仓库 `/Users/singularity/Desktop/tflt_digai/tflt`，分支 `loopscope`，读取时 HEAD 为 `014cb577e387fde976bf9b649d066f3577686c9b`，固定基点祖先检查通过。工作区已有其他阶段修改及未跟踪文件，保持原状；此记录不是执行基线授权或实验验收。

### 2026-11-06 · Gate C 三档短测范围更新

执行侧回报 c6 已 RUNNING（task 01a1af7916f3e958bcdad7a64f57b28b），分档结果待采。用户确认 c4 FULL SP 因利用率低被平台终止，授权执行侧用释放的 16 卡提交独立 c7 FULL SP 三档短测。c7 使用 GPU 分片 AdamW，沿用 c4 的 beta 和 s_ref。c6 与 c7 各用 16 卡，项目同时占用上限 32 卡。

两项短测均按每卡 microbatch 4→8→16、对应 accum 4→2→1 执行，global batch 256。每档 7 个自然长度 batch 加 1 个长度 4352 的压力 batch，以各 rank 最小预计显存余量 4 GiB 控制上探。c7 当前记录为已授权、待提交回执。正式训练重提与 Gate C 验收均在本次范围之外。

执行侧后续回执：c7 FULL SP 已受理，task `01a1af7b38ea11893b800d9e489fb0c1`，job `expr_msprobe_qwen4b_v1_sp_gpuadam4to16_20261106141042`，申请 16 GPU。唯一 observer 同次查询为 c7 `QUEUEING`、c6 CE `RUNNING`。c7 执行包位于 `.planning/phase14/gate_c/c7_sp_gpuadam4to16_20261106`。两项短测的分档实测结果待执行侧回传。
