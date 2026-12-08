# Gate A：混合架构适配与数据合同

```text
COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
PHASE=13-2
GATE=A
PLANNING_THREAD=01a1e477-3590-7042-ae01-13cb36a554ea
EXECUTOR=01a1e47f-16f5-7263-a2f2-6ddd5335028b
CANONICAL_TITLE=第13-2阶段-Gate A-LoopScope-Hybrid-Adapter-and-Data
MODEL=gpt-6-astra
THINKING=high
```

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill与references/protocol.md。只向planning报告问题/普通权限缺口；不绕过planning停摆。本阶段以脚本监控代替旧轮询模板，A无长云任务不创建监控。终态唯一GATE_A_FINAL_AUDIT或真正BLOCK，向上述planning投递并保留成功回执，失败输出TERMINAL_DELIVERY_UNCONFIRMED。本协议要求的终态消息已获用户显式调用技能授权。

## 身份与读入

仅在control与本handoff绑定你的exact thread后执行。工作区/branch/base见control；先读AGENTS、control、contract_v1、plan及方向交接文档，确认git根、branch、HEAD、dirty及祖先关系。旧dirty只读。Git状态变化可来自其他阶段，不盲回滚。

## 目标与工作顺序

1. 核验OSS metadata与实际支持Qwen3.5的固定Transformers源码版本；核验嵌套decoder/norm/head、linear/full层、cache状态字段/原地更新、mask路由。交付明确loader profile与锁定环境建议，不只信config版本字段。
2. 准备四bench校准和正式身份清单、来源revision、实际数量、抽样与示例排除；按contract进行GPQA隔离、BBH外抽、MMLU LOO。数据合同只使用身份/题面/模板，不做target正确性分析。冻结可执行Panswer anchor语法建议及任务prompt，交planning决定。
3. 新增最小独立Qwen3.5 adapter/cache事务与dual-probe采集接口，接入可用随机小型混合模型CPU fixture。实现需要的局部hook/状态恢复，不把旧wrapper泛化为大框架。保持老模型路径不变。
4. 针对性验证：KV/conv/recurrent及flag回滚、stash单次提交、多token连续decode、四种窗口起点相位、题间清理、卸载hook恢复；P0 attention-valid位置、答案marker合token/布尔/缺失定位、真实norm/head避免double norm；manifest隔离和等权聚合小fixture。无需真实4B权重推理。
5. 提交Gate evidence、后续最小真实预检命令/环境/显存与时间估计、未闭合项，明确CPU fixture不能证明GPU真实路径通过。

## 允许范围

- 新文件：src/tflt/loopscope/phase13_2/、scripts/loopscope/phase13_2/、tests/test_phase13_2*.py、docs/loopscope_phase13_2.md；证据/manifest在.planning/phase13_2/gate_a/。不得修改规划拥有的control/contract/plan/handoff。
- 允许只读历史代码/数据清单/旧预测schema。可从用户OSS模型目录读取config/index/tokenizer/template小文件；官方数据源与HF/Transformers官方源码只读下载，并固定版本。不要下载整套4B权重到本机；数据保存外层资产/数据/phase13_2/，不提交Git。
- 允许本阶段隔离虚拟环境安装固定依赖、CPU小模型与合成数据测试；不修改共享环境/凭据。不读取gold做selector或正确性筛选。
- 允许在loopscope上仅提交自己新增代码/测试/runbook，单一目的，先测试；不提交旧dirty、模型/数据/完整日志。无push、远端写入、云调度/GPU、SSH/VPN、正式推理或其他Gate权限。阿里平台操作如确需只读，先读本机README与whoami，不输出token。
- 老src/tflt/wrapper.py、cache.py、phase11/13 runtime等保护路径只读。若独立适配无法挂接，提交最小可复现原因与精确diff建议由planning授权最小桥接，不先写保护文件。
- 可最多3个并行subagent做当前Gate窄子任务，不能nested spawn、Git整合/remote-write/GPU/终态或跨Gate；executor审阅整合。

## 验证与验收

基础命令：`git status --short --branch`、`git rev-parse --show-toplevel`、`git branch --show-current`、`git rev-parse HEAD`、`git merge-base --is-ancestor 4f59bd93eca4da3cbf458a93508f91c5b23912bc HEAD`。
针对性测试命令：`python -m pytest -q tests/test_phase13_2*.py`，记录使用解释器、依赖与exit code；若项目测试依赖要求不同，在runbook中记录实际等价命令。提供manifest verifier和fixture命令，不创建镜像实现测试。

must-pass仅三项：数据身份/示例隔离闭合；混合缓存正常路径CPU fixture与采集位置验证闭合；运行环境与真实预检路径可执行且局限诚实。planning直接查看这三项，不重复完整测试。真实load未知是B的目标；无法取得必需模型源码或数据才是A材料阻塞。

Agility budget：最小独立profile+事务adapter+manifest；只测上述正常路径；最早真实实验在B；通过这些检查就交付，不加通用防御框架或重复历史审计。不生成/要求内容摘要值。

允许同Gate低风险CPU工程修复直到有实质进展，保留失败证据；科学配置/数据变化、保护路径、资源权限交planning。普通验收修复最多一次打包循环，原根因未解或修复引入材料回归才第二次。

终态证据包括exact身份、最终branch/commit/dirty、自有变更、命令与exit、source/manifest/test路径、真实验证与未验证边界、未做的动作及请求PASS/PASS_WITH_FIXES/BLOCK。不得自行宣告PASS或进入B。
