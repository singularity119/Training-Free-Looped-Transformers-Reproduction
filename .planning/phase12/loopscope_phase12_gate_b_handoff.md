COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=B
EXECUTOR=01a1776a-bde8-7bb3-b04d-fbab73fb132e
CANONICAL_TITLE=第12阶段-Gate B-LoopScope-推理评分预检
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
HOST=local
STATE=AUTHORIZED_EXECUTION_GO

必须实际完整读取 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 及references/protocol.md；并读本机lingjing-h20-eval与quake-train技能、AGENTS、本control、contract_v1、plan、A acceptance。ordinary权限问题报planning，不绕过planning向用户反复确认。用户授权独立Gate派发/终态回送；终态向上述exact planning ID send_message_to_thread，保留确认；失败标TERMINAL_DELIVERY_UNCONFIRMED。仅planning判PASS。

## 准入与目标
A已PASS，commit71ba4b519efe7eac119f5fc71bcc9003fb674a05；repo=/Users/singularity/Desktop/tflt_digai/tflt branch=loopscope。每次写入/Git前核对HEAD/dirty/祖先；保留Phase11/D14并行变化及planning文件，不能reset/stash/覆写。核实当前HEAD并记录与A之间变动，不重审无关Gate。
目标是隔离实现Phase12五组推理与盲提取/独立评分路径、精确tokenizer渲染，以及小卡池单H20同路径非测试smoke。不是formal acquisition Gate，不运行真实测试题模型forward/预测/accuracy，不能跨入C。C须新线程。

## 科学与输入
科学以loopscope_phase12_contract_v1.md和plan为准。三个benchmark/五组全固定；窗口zero-based15..18闭区间、boundary15..19；沿D11 BF16/block/full/cachefirst/alpha1beta0/h1/K；Native和Loop无谱衰减，C2/current_t/K2/.5与F3/fixed_t0/K3/.9全程谱衰减，不能靠lambda0近似普通Loop而引入方向计算副作用。复用既有数值core并直接核调用链，不修改core。
OSS gold-free仅拉取 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/inference/；不要递归父prefix或scoring/。本Gate可完整tokenize8583真实输入但不得真实模型推理/读取gold。指定模型OSS users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/ 只读；本机可下载完整tokenizer文件作CPU验证，禁止下载权重。实际HF revision未核实保持UNVERIFIED_OSS_COPY。runtime seed及8192/原生EOS/greedy均按合同。

## 工作包
1. 新增Phase12独立配置、worker、launcher和命令；复用最小已有单卡推理数值路径。去掉D11三组/GPQA448/自动gold评分/A100硬编码，不原样启动D11 start。不改旧脚本；允许新增旁路调用已有函数。记录prefill/decode实际loop和干预行为、每题raw/token/seed/EOS/长度/失败/成本。
2. 使用实际OSS tokenizer完整8583输入，验证原生单user chat投影与无输入截断、input+8192<=262144；五组同题相同输入，保存长度摘要和可读来源。正式pool与synthetic smoke分离。
3. 实现冻结LogiQA/BBH各原生type及MATH final-box+MathVerify精确依赖/超时。先盲提取封存，再独立评分命令；synthetic数据可含synthetic gold验证流程，不读真实gold。覆盖实际存在的多box/末box损坏、选项文字碰撞和明确final冲突、原生非选项类型、Math超时状态；不穷举对抗测试。相同typed final不得因原始标点差异误判冲突。结果保留分母与状态。
4. CPU验证16个rank的42915配置样本完整互斥分片/合并及rank路由；每benchmark五组闭合后封存，正式全套完成才授权D评分，不自动unseal。完整套件调度不受先完成结果影响。
5. 单H20小卡池<30min同入口非测试synthetic smoke，覆盖五组和任务答案形态、真实CUDA、loop、EOS/write/盲提取、对象回读。只在synthetic任务上允许短生成上限以验证路径，不能称其证明8192容量。用可控非测试较长输入/输出测内存与吞吐（仍<30min）并明确未实现的长形态；保守batch1/packing1，不以短测试外推多worker packing。
6. 交付可审阅正式C资源方案：16H20双节点8+8或实际平台相符拓扑、quota h20_agi_large、保守packing1、分片/数据URI、预算估计、正式启动最小可保留canary和拓扑验证步骤；不提交C。

## 权限/资源/外部写
用户2026-10-26已授权formal灵境h20_agi_large16H20；最新补充短预检可省略quota_project走小卡池。本Gate授权单H20实例（优先平台支持的H20单卡96G规格）、总1卡、提交参数完全不含--quota_project，不能借默认配置注入保障额度组；核实实际回执。单次<30min；最多3个GPU尝试、累计最多1.5GPU-hours，失败保留且只修同科学工程问题。额度/实例不可用报告planning，不改为16卡或其他quota；不改用户全局CLI配置。提交前核实镜像/依赖与现有身份，只用现有凭据，不输出secret。不得抢占/取消/修改D14或其他任务。不得HPC/SSH/VPN/浏览器UI；CLI/API可用。若资源只能UI查，记未核实并凭安全CLI响应报告，不操作Chrome。
本Gate单目的必要代码提交/推送loopscope允许（按现有Git remote/策略，若操作阿里代码平台先读/Users/singularity/.config/alibaba-code/README.md并whoami）；允许用fresh OSS code bundle部署，不改外部部署repo。新增OSS只在 users/557030/tflt/phase12/gate_b/<fresh-attempt>/，不覆盖删除/ACL改动；仅拉inference、模型只读；所有日志/outputs不含真实gold。

## 可写范围
新增src/tflt/loopscope/phase12_*.py、scripts/loopscope/*phase12*、configs/loopscope/phase12*、tests/test_phase12*、docs/loopscope_phase12*、.planning/phase12/gate_b_*证据。可以必要修改A新增phase12_data helper以实现合同，但保持已发布输入内容/顺序/身份不变并做受影响检查。不得改planning-owned control/plan/contract/handoff/acceptance，不能改wrapper.py/strategies.py/cache.py/config.py或phase11 runtime；需要protected变更给最小复现/diff报planning。外层资产/数据/phase12/gate_b_<attempt>与资产/报告/phase12/gate_b_<attempt>可写。默认不提交数据/结果/venv。

## Agility budget与验收
最小增量=五组旁路worker+冻结parser/两阶段封存接口；关键验证=实际tokenizer全输入、合成评分/超时、16rank分片、单卡同路径五组smoke。只跑相关test，不全仓回归、不通用框架、不重审A数据。验证充分立即交付，不能扩大参数或反复硬化。CPU同科学低风险修复不限，GPU修复受上述卡时/次数包络；保留失败attempt/fresh重试，不覆盖。
最多3个并发有界subagent，仅本GateCPU/只读工作；不能Git整合/远端写/调度/终态/再委派，绑定executor独立承担提交、整合、终态。
短任务优先同步跟进；若稳定RUNNING约60s且需后台等待，唯一executor-owned smoke10min heartbeat，健康静默；终态先暂停/删除，准确唤醒同executor继续验证，不把attempt失败自动BLOCK。记录exact task/model/backend/root/executor/planning及工具确认；回送失败用relay。规划不轮询。
终态GATE_B_FINAL_AUDIT或真正BLOCK：源码/dirty/改动、命令退出码、tokenizer统计、合成证据、job及终态、raw样本/封存回读、实际显存/吞吐/卡时/OOM、formal资源方案及未核实项。1–3决定性事实由planning验收；无正式预测与gold访问。若单卡smoke通过但16卡拓扑未实测，明确由C正式retainable canary闭合，不伪称全量通过。
