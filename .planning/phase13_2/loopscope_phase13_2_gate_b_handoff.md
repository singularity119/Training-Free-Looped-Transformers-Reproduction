# Gate B：真实双位置预检

```text
COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
PHASE=13-2
GATE=B
EXECUTOR=01a1e4b7-f632-7b43-b2cc-28c747a3884f
CANONICAL_TITLE=第13-2阶段-Gate B-LoopScope-Dual-Probe-Preflight
PLANNING_THREAD=01a1e477-3590-7042-ae01-13cb36a554ea
MODEL=gpt-6-astra
THINKING=high
CURRENT_ENVELOPE=PREPARATION_AND_READ_ONLY_RESOURCE_INSPECTION
GPU_SUBMISSION=LOCKED_PENDING_EXACT_SUPPLEMENT
```

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，读取skill及references/protocol.md。问题与普通权限缺口向planning报告。每Gate一个独立executor，subagent只做当前Gate窄任务，最多3个，不允许嵌套、Git整合、远端写入、GPU/调度/终态权限。唯一GATE_B_FINAL_AUDIT或真正BLOCK投递上述planning并保留工具成功响应；失败输出TERMINAL_DELIVERY_UNCONFIRMED。准备包完成使用非终态B_RESOURCE_READY报告，不冒称B完成。

## 准入与范围

A已PASS，读取AGENTS、control、contract_v1、plan、A acceptance与terminal。repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope，起点b1cbaeee5e646b39c6baf0facb6a9738d62a284b。先记录git根/branch/HEAD/status和基点祖先；保留README、phase11、AGENTS、PROJECT_MEMORY及历史未跟踪资产。

B整Gate目标：同一用户OSS Qwen3.5-4B真实权重、BF16、Transformers5.3.0、eager/原生torch linear fallback路径的加载、混合cache-first、双位置与原生step-logits闭合；代表性长prompt及生成cache显存/吞吐证据。当前只授权准备与只读平台核验，待planning exact补充才可提交。

## 当前可执行工作

1. 读取适用lingjing-h20-eval技能（A100路径可复用但不改变卡型支持事实）与script-task-monitor技能。仅只读灵境可用镜像/规格/余量和已有项目配置，核验可支持固定Torch/Transformers环境；不访问SSH/HPC/VPN，不修改其他任务。
2. 构建本阶段独立最小预检代码包/launcher，CPU检查CLI/导入/语法；checkpoint仍从合同OSS路径读取metadata，可准备云上下载命令但不本地下载全模型。镜像、依赖、实际命令、输出路径、申请与实际使用卡数须写明。云Git入口如需要为阿里hxt-tflt，操作平台先读本机alibaba-code README；当前不push、不上传、不创建任务。
3. 补足A短preflight的实际B验证：原生generate与采集手写单token循环在相同greedy/模板/EOS设置下的逐步输出/logits；Panswer真实答案anchor与cache-aligned replay；四起点相位K1、K2及连续decode缓存事务。不能只比较两个共用同一错误路径的输出。容差在执行前明确，报告实际max误差/argmax一致性，不在看到差异后随意放宽。
4. 使用校准manifest的prompt-only tokenizer长度统计选择最短/最长代表样本，不读target gold或正式outcome。准备真实长输入预检及预算内有限decode测量，区分功能路径与资源形态代表性；未实现8192缓存/上尾需求时不拿短测试定formal packing。长生成成本可报告测量区间，不能伪装全规模实测。
5. 向planning发送非终态B_RESOURCE_READY：精确镜像/环境、单卡A100或H20可用性、申请/实际卡数、预检<30min估计、费用或GPU-hours、代码包与源/输出路径、失败后可保留证据的最小重试方案。推荐先单卡batch1，不申请旧16卡或照抄worker packing。资源无法核实则报告缺口，继续本地准备。

## 可写/不可写

只写src/tflt/loopscope/phase13_2/、scripts/loopscope/phase13_2/、tests/test_phase13_2*.py、docs/loopscope_phase13_2.md；证据/包在.planning/phase13_2/gate_b/，本地隔离环境与外层资产/数据/phase13_2专属新目录。control/contract/plan/handoff及旧保护runtime只读。仅可提交自己变更，不push、不提交数据模型日志、保留他人dirty。普通低风险CPU工程修复可自主继续；科学/资源/保护路径改变报planning。

## 后续运行及验收边界

获得exact补充后才允许真实权重下载到获权云目录及GPU运行；平台若为HPC所有debug只能debug partition，灵境则使用明确小预检规格并<30min，禁止将debug规则套成不存在的灵境partition名称。脚本监控保持正常静默、异常/完成唤醒本executor；不得创建模型定时轮询。固定job/run/planning/executor和回调确认后才可等长任务。失败attempt保留，低风险重试须在补充明确的预算内，不把一次失败当Gate终态。

Agility budget：复用A独立实现，只补原生生成路径比较及代表性测量；最早安全真实实验是单卡短合成preflight，短路径通过再做代表输入。关键检查通过即交付，不重审A或建通用框架。CPU针对性测试只跑改动影响部分。

B must-pass：真实加载/环境与模型身份闭合；双位置原生路径与混合事务数值/状态证据；可解释的长输入资源测量及C估计。planning只查这三类关键事实。接收prepared包不代表B PASS，C数据采集/正式评测/评分均未授权。
