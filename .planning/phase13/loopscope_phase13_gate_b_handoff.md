COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR

# Gate B — Local-Filter-Implementation

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；实际读取skill及references/protocol.md。exact executor见control，未绑定不写。规划收件人01a19b71-a6dc-7bb1-aaba-c3e385861a4c；唯一GATE_B_FINAL_AUDIT/真正BLOCK须工具成功确认，失败给TERMINAL_DELIVERY_UNCONFIRMED。只向规划报告权限问题，不自判PASS或跨Gate。

仓库/branch/revision见control。先读AGENTS、new_device_handoff、phase13 plan/control、gate_a_acceptance及gate_a/evidence。A PASS提供最小实现准入。保护全部旧dirty，不能reset/stash/覆盖、提交无关文件。

目标：实现新A/B/B-MN局部滤波器及逐题prefill t0/t1 bank、decode冻结复用，六组统一runner/诊断接口。冻结科学以plan及A acceptance为准，lambda0.5/gamma1、K2、零基inclusive15:18、h.5、cache first、block/full、排除special/pad有效行，非目标行不变。B-MN匹配自身当前残差的反事实B范数。旧C2保持旧语义，不能改零矩阵行为。先用独立phase13模块复用旧入口，禁止修改wrapper/strategies或phase9–12代码。

写权限：src/tflt/loopscope/phase13*.py、scripts/loopscope/phase13*.py、tests/test_phase13*.py、configs/loopscope/phase13*、docs/loopscope_phase13.md、.planning/phase13/gate_b/新工件；人类报告外层资产/报告/phase13/gate_b/。文本修改apply_patch。可做针对性本地CPU测试，使用已有环境；不安装重型新环境。允许仅自己新增实现文件单目的本地commit，禁止push及收录他人dirty。不可改规划control/plan/handoff。

无GPU、模型执行、SSH/VPN、云提交/远程写入/新数据下载；准备C运行配置与exact GPQA pool恢复方案即可。缺pool不阻塞本地合成实现，C准入须恢复原pool，不伪造或换源。禁止读gold或生成新真实成绩。

验证：针对零/恒等、近重根、(10,9,1)、完整谱阈值/尾保持、局部区别、matched norm、bank隔离与decode不重新拟合、原dtype回写和非目标行不变；CPU可用torch则覆盖真实实现，否则明确剩余GPU检查。按实际新增文件运行 pytest -q tests/test_phase13*.py（在报告列出展开后的精确文件和退出码），只对相关入口做CLI/import检查；不重复全套历史测试。确认640身份与48诊断被runner保持、不把Native虚构成loop轨迹。

Agility budget：一个独立算子/runtime增量、六组入口及有界诊断。最小测试通过立即交付，不造通用框架。最早真实实验C；B不能为了工程检查偷偷提交GPU。规划验收仅算子测试、bank路径、runner科学配置三个关键事实，CUDA/BF16真实执行与资源packing留C预检。

本Gate低风险工程修复可持续，科学/保护路径变更需规划补充；最多一轮普通合并验收修复。最多3个并发窄subagent，无Git/远程/GPU/终态权，主executor整合。无长任务监控。终态含最终revision/dirty、改动、命令退出码、证据、未测项、C准入缺口；不得宣称实验收益。
