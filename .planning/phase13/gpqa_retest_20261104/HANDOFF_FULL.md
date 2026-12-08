# Gate F — GPQA18 full acquisition

COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=F
CANONICAL_TITLE=第13阶段-Gate F-LoopScope-GPQA18全量采集
PLANNING=01a19b71-a6dc-7bb1-aaba-c3e385861a4c
EXECUTOR=01a1a5b4-5753-7d22-b9a4-3595933fa33e
STATUS=AUTHORIZED

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill及references/protocol.md，并读取quake-train、script-task-monitor。问题和常规权限只报告规划；不得绕过规划反复向用户停摆。subagent仅当前Gate窄工程任务，无Git整合、远端写入、GPU/调度或终态权限。executor负责唯一监控、终态续接、最终交付及可见送达确认；未确认则TERMINAL_DELIVERY_UNCONFIRMED。Gate E已关闭，不复用为本Gate executor。

## 最新用户授权（覆盖准备阶段限制）

2026-11-04用户明确允许进入下一Gate，准备云资产并提交全量；随后确认：
- 8卡A100，沿用`a100_agi_large_16`；单机`A100-8x-640G`，总卡数8。
- 跳过独立预检，直接全量18组，每卡6worker，共48个独立batch1 worker。此明确选择覆盖原独立预检/packing实测准入要求；不能为满足旧检查而伪造预检证据或偷偷提交预检任务。
- 不下载新模型；灵境任务直接通过OSS读取第13阶段此前一直用的同一checkpoint。用户已将“精确新HF快照”选择覆盖为“既有Phase13 OSS checkpoint”，不再因缺HF revision证明阻塞。
- 实际既有挂载：`/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507`。对应OSS前缀按旧experiment、mount配置核实，不猜测改写。保留`model_revision=UNVERIFIED_OSS_COPY`及用户选用历史副本的事实；不得伪造cdbee75 revision下载回执。

正式18组全部授权，保留原两批次顺序，第一批六组完整后自动继续第二批12组，不等待成绩，不再次询问已授权正式提交。当前GPU packing6未在本轮新环境实测，必须披露，不能冒称已验证。

## 目标与冻结科学范围

复用Gate E已验收实现，18×448=8064次全新生成。Native/LoopK2/C2/A/B/B-MN共2688先行；剩余12组5376随后。无lag1；所有题原identity及已展示选项不变；精确prompt沿prompt_v1.txt，单user原生chat/add_generation_prompt=True。8192、greedy、BF16、batch1、窗口15–18、K2/K3步长1/K、cache first/full decode及所有谱参数均保持。不得复用上次旧prompt raw充当本轮输出，不读gold或重建option_source_indices。

模型revision合同、worker verify_snapshot及正式preflight_evidence校验须以最小明确改动支持上述用户覆盖。新增独立full授权配置/可读来源记录，不改Gate E历史验收来伪装此前已准备就绪。保留模型架构/config/tokenizer/权重索引完整性及旧路径一致性正常加载检查，不将文件名/metadata一致冒称权重revision已证。

Native不挂wrapper；普通Loop无残差callback；旧谱组及C2用Phase11Runtime，新A/B/B-MN用Phase13Runtime。所有18组同一最终环境。首选已准备官方cu121基础镜像+隔离Torch2.3.1/Transformers4.51.3；有实际不兼容、 bounded工程修复失败证据时，用户已允许回退旧成功官方Torch2.10/cu128+Transformers4.51.3。直接正式启动若触发回退，不能混合两环境有效输出；先向规划报告如何保留失败证据并统一最终面板，不据答案表现选环境。

## 路径、权限与实现

仓库`/Users/singularity/Desktop/tflt_digai/tflt`，loopscope，基点014cb577e387fde976bf9b649d066f3577686c9b及Gate E新增文件。先核当前branch/dirty，保护所有历史dirty及wrapper/strategies/cache/config。允许必要的本轮入口、部署、配置和针对性测试变更；不自动commit/push、切分支、reset/stash或改其他Gate文件。

允许当前Gate所需平台只读检查，上传代码/输入/配置到新独立OSS根，正式提交、状态/日志/产物回读和最终封存。禁止本机模型权重下载、HF模型权重获取、新训练、SSH/HPC、gold访问/评分以及改写旧模型/旧输出。输入只用`资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json`，不读sealed映射。

新云根限定`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase13/gpqa_retest/<fresh_run_id>/`及匹配Jindo挂载；模型只读旧用户270228路径。小型源码/config/证据可本地，模型在灵境侧读OSS。输出分组逐题立即关闭/回读，448唯一有效记录才封组，第一批六组完成才第二批，最终8064完整覆盖。缺失/无效写fresh attempt，首个有效记录唯一规范，不因截断/提取失败重生成。

根据实际需求只打包运行依赖与本轮增量，保留既有__init__.py所需lazy-import行为，不把无关评分dirty混入。平台Git hxt是引导路由，不代表本地未推送源码已部署。绑定实际staging路径和文件清单并回读；不新增digest。

沿历史身份557030、需求10923、region zhangbei、shared_mem16G、Jindo/benchmark候选，提交前现场核实际权限、需求、额度与官方镜像。必要中文model_task_desc明确GPQA448×18、旧Phase13 OSS模型、新prompt、8A100×6worker、不预检、无gold。提交说明里写真实model provenance，不抄旧精确revision描述。遵守当前sandbox网络/文件审批，不绕过。

## 执行、故障及监控

不安排独立预检或额外GPU科学试验；正式入口正常启动检查仍须验证挂载/依赖/模型/tokenizer/实际GPU/layer/cache和写出通路。保留OOM与失败attempt，禁止静默降并发或换卡；若6worker不可运行，停止受影响child防止无效消耗并报告规划，用户指定packing不自行改。同一环境同一资源科学配置内可做低风险工程修复及仅缺失/无效fresh重试，成功pair不重复。提交结果不明确先查真实job，禁止盲重提；不取消其他历史或用户任务。

真实job ID受理后即建立唯一executor所有的后台脚本监控（含排队）；正常静默，异常/完成唤醒exact executor。本Gate完成/异常由executor处理并最终发GATE_F_FINAL_AUDIT或真正BLOCK到规划，记录送达。脚本不自动重提；无高频agent heartbeat。即使规划当前turn结束，executor仍承担完整采集/封存/交付责任。

本Gate机器证据放`.planning/phase13/gpqa_retest_20261104/full/<fresh_run_id>/`，中文报告放外层`资产/报告/phase13/gpqa_retest_full_<fresh_run_id>/`。首次提交后及时向规划回真实job ID/URL、状态、模型来源、镜像、资源、输出根及监控路由。终态交付18组覆盖/失败/截断、raw路径、实际环境/资源/申请卡时、源码差异及授权偏差；不作ACC/排名。完整raw交规划验收后，下一评分Gate另行授权。

## 依据

- `planning_acceptance.md`、`preparation/EXECUTION.md`及Gate E代码/验证记录。
- `plan_manifest.json`/`prompt_v1.txt`：仅model来源与预检准入按本最新用户覆盖，其余科学参数保持。
- 旧提交和模型路径：`.planning/phase13/gpqa_full/expand_20261103T024500Z/repair8_r3/{submission.json,experiment.json,deployment.json}`。
