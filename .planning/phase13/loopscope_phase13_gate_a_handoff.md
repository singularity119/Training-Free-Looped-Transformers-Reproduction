COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR

# Gate A handoff

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；实际读取skill和references/protocol.md。
Exact executor 以同目录 control 的 EXECUTOR 为准；未绑定不得写入。标题：第13阶段-Gate A-LoopScope-Contract-and-Provenance。规划收件线程01a19b71-a6dc-7bb1-aaba-c3e385861a4c。只向规划报告权限与科学问题，不自行扩权。唯一终态 GATE_A_FINAL_AUDIT 或真正 BLOCK；工具成功确认投递，失败时给 TERMINAL_DELIVERY_UNCONFIRMED 可转交副本。不得自判PASS。

先读AGENTS.md、docs/new_device_handoff.md、phase13 control/plan及按需Phase9–12原始合同/代码/工件。仓库/分支/起始revision见control，确认已有dirty，严禁reset/stash/覆盖或提交无关文件。

目标：为冻结首轮提供直接证据，不执行模型推理。核对C2准确window索引、Euler参数、current_t、prefill/decode bank和模型/tokenizer；核对GPQA既有数据版本、prompt、预算与评分；定位LogiQA/BBH源和统一六组parser；按plan选择身份清单（不读gold作选择），核对旧对照可复用性。直接检查Phase9 matched-norm/lag1运行证据及谱诊断覆盖，不以字段存在当采集完成。读ReSN v6 §3–5，列清理论与局部操作区别。

写入仅限 .planning/phase13/gate_a/ 的新文件与外层资产/报告/phase13/gate_a/；不得修改规划control/plan/handoff或共享代码。可在该目录写小型CPU合成验证脚本：零/恒等、近重根、(10,9,1)、阈值方程、尾部保持、局部与全矩阵差异、B-MN定义。不能为此构建正式runtime或通用框架；B负责实现。项目文本写入必须apply_patch。无Git提交/push，无云/SSH/VPN/GPU/调度/远程写入/模型下载；可读本地源数据与历史结果，可读取公开论文/文档。必要的新数据下载先报告具体缺口。

Agility budget：最小增量为一份provenance表、完整选题身份清单、算子数值核验与冻结建议。仅运行此Gate合成测试和轻量源计数，不重跑历史测试或模型。最早真实实验在C；当前只产其可执行合同依据。事实闭合后停止扩展检查。CPU命令与退出码记录在gate_a/evidence.md；如本机无torch可用numpy验证数学，不为Gate A安装重型GPU环境。

验收必须支持三点：1实际旧配置/数据/prompt/评分路径可定位且无科学漂移；2两个算子和B-MN边界可实现、最小合成检查通过；3预定面板身份/计数、诊断范围与资源成本依据明确，未证实项明示。可提出窄修订，不自行冻结科学差异。GPU-hours无证据就给未知及估算所需测量，不虚构。

可进行同范围低风险工程修复，保护失败证据；普通验收最多一轮合并修复。可最多3个并发窄subagent，只读证据或CPU核验，禁止其Git/remote-write/GPU/terminal。Gate A无长任务监控；后续若长任务需exact executor自唤醒路由，观察者不得重提。

终态packet含身份、branch/revision/dirty、改动清单、命令/退出码、关键证据路径、缺口与偏差、未做动作及请求规划裁决。没有下Gate权限。
