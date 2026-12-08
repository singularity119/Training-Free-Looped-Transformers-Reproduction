COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
Gate J：LogiQA与BBH全18配置重测；用户最新明确：速度为先，抢时间，快速组织提交包迅速提交全量任务。
授权立即准备、最小必要验证、灵境提交、监控、完整回读、统一最终选择v1提取封存后评分。模型gpt-6-astra/low。
按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取该skill与references/protocol.md，并读取quake-train skill。普通操作无需重复用户许可。

项目 /Users/singularity/Desktop/tflt_digai；代码tflt。planning chat=01a19b71-a6dc-7bb1-aaba-c3e385861a4c。此创建消息即授权，exact executor为本新聊天ID，自行记录绑定，不等待二次放行。
最新范围覆盖“只补12组”：LogiQA 256题、BBH固定四子任务各64共256题，全部18配置重新生成，9216唯一pairs，不复用旧六组输出。只这两个基准；不重跑GPQA/MMLU-Pro，不扩大完整测试集。
18配置精确复用已成功Gate I MMLU-Pro及GPQA18 manifest：Native,LoopK2,C2,A,B,B-MN,K2_fixed_t0_lambda0.1,K2_fixed_t0_lambda0.5,K2_fixed_t0_lambda0.9,K2_current_t_lambda0.1,K2_current_t_lambda0.9,LoopK3,K3_fixed_t0_lambda0.1,K3_fixed_t0_lambda0.5,F3,K3_current_t_lambda0.1,K3_current_t_lambda0.5,K3_current_t_lambda0.9。C2=K2 current_t .5；F3=K3 fixed_t0 .9。
冻结原LogiQA/BBH题目identity/顺序/实际选项/prompt与BBH示例，沿用Qwen3-4B-Instruct-2507旧OSS模型、greedy/BF16/8192/batch1和成功runtime，模型来源标记沿旧记录。不得本机下载模型。
资源用户指定a100_agi_large_32，总16卡A100；核实当前规格和额度。复用Gate I成功16卡提交包/官方镜像/launcher/隔离环境，只改面板及输出路径。保持独立batch1 worker，不改变科学参数。速度第一：只做阻止错题集、错模型、错配置、错资源、重复提交的必要检查；可复用同关键路径成功证据，必要最小preflight直接覆盖正式有效样本，不重新搭建框架、不全面审计历史，非阻塞文档放受理后。通过必要检查立即正式提交，不停在准备报告。
重点入口：
tflt/.planning/phase13/mmlupro10_20261110/formal1_20261110024825/（package、submit_once.py、receipt、运行配置）
tflt/.planning/phase13/gate_c/full16_20261102T145828Z/（原LogiQA/BBH数据与生成）
资产/报告/phase13/logiqa_bbh_unified_20261110/（原identity、v1规则；生成/提取时不读取gold）
tflt/.planning/phase13/gpqa_retest_20261104/（18配置运行）
新证据tflt/.planning/phase13/logiqa_bbh18_20261110/；报告资产/报告/phase13/logiqa_bbh18_20261110/。保留旧输出，fresh云目录。无push/HPC/SSH/删除旧资产/扩大资源授权。必要低风险工程修复与缺失无效pair fresh重试授权，同一时间任务申请不超16卡，保留失败证据；提交响应不明先查重。平台任务说明写清模型、两基准18组9216条、输出及目的。
最快交付：先回报正式task/job/URL/状态及实际提交配置，严格区分NEW与模型运行；不要等评分才回报受理。唯一静默脚本监控，异常/终态唤醒本执行线程；可用script-task-monitor skill，不定时agent空转。完整回读9216条、同题覆盖/唯一性/18配置路由，gold-free最终选择v1提取/复核、封存后评分C/W/U、固定分母、相对Native和同KLoop差值及配对；无新增显著性family。
终态GATE_J_FINAL_AUDIT交planning验收；若跨聊天投递工具当前权限不可用，写TERMINAL_DELIVERY_UNCONFIRMED及本地终态路径，不声称已送达。subagent仅窄工程子任务，无独立提交/GPU/Git/终态权限。


绑定：EXECUTOR=01a1c445-0574-7272-b4f3-9e44668659b1。最新用户允许gpt-6-astra默认推理档位，覆盖上文low。创建首条已完整授权。
