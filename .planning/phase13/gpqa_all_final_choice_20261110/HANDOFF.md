# Gate H：全部历史GPQA统一最终选择v1评分
COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
PLANNING=01a19b71-a6dc-7bb1-aaba-c3e385861a4c
EXECUTOR=01a1c160-3229-77f2-8386-e70a2b9e271b
TITLE=第13阶段-Gate H-LoopScope-GPQA历史统一评分

用户2026-11-10要求：所有做过的GPQA实验，根据最终选择v1拉各配置结果；随后明确同意新建独立执行聊天。该请求授权已有输出的离线统一重评分与必要的来源读取，不授权新推理。按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，读取实际skill、references/protocol.md及tflt/AGENTS.md；旧AGENTS的huangxutao技能路径使用本机singularity等价路径。

## 目标与权限
完成全部历史GPQA Main实验的批次×配置统一表，不是再拼接S0/S1/S2/D13旧分数。覆盖D/2048（D2为同raw视图）、D4完整18配置、D5两个repeat各5配置、D6全部12条件、D8/D9/D10/D11/D12/D14、Phase13首轮128/旧prompt448/新prompt18×448。搜索本地索引补漏其他真正GPQA实验；SuperGPQA不是GPQA，不混入。D3不平衡pilot单列，不伪装完整面板；426快照与128子集标从属，不能双算为独立样本。D5 reference指向D4，共享Native标复用。
允许本地CPU脚本、既有预测及raw读取；按本地精确manifest只读取回OSS/GitHub已存在输出，不进行远程写入。HPC/SSH/VPN不可达的既有限制保持，不尝试连接。缺失来源向规划报告，继续处理可用批次；不能用旧汇总补v1成绩。无GPU、模型forward、外部模型API、新采集、云任务、push、旧文件覆盖。保留全部dirty，protected runtime不改。

## 唯一规则
权威：资产/报告/phase13/明确最终选择与统计口径_v1.md；具体落地参考 .planning/phase13/gpqa_retest_score_20261108/20261108_gate_g/RULES.md。
接受最后完整且未撤回的明确承诺；格式不强求；文本只按实际选项唯一映射，不解题。标签文本冲突、未解决选择、后续撤回或继续未完推理保留U。截断既不自动接受也不自动拒绝。完整输出须保留；thinking模型优先已完成final承诺，不能拿推理中候选代替最终答案。先固定适用于所有批次的区域/承诺解释并记录，不随结果调整。
已有本次G的v1封存预测可核对规则/身份/来源后复用；历史D13与Phase13早期预测不能只改版本标签：检查规则差异，尤其撤回、截断、标签文本冲突；需要的条目做遮蔽gold/旧分数/批次配置的重新提取。自动规范终答与语义复核分开标注；regex候选不是完成复核。可复用已有无gold证据，但不得依正确性选答案。父线程已见历史汇总须披露；子任务只获得匿名输出/实际选项。最多3个并行窄复核子任务、无嵌套/外部写入权限。按明确记录的批次在新预测封存后关联已有gold，不让已评分结果改变后续规则。

## 来源入口（相对cwd）
- 资产/报告/phase11/gpqa-results-inventory-20261022T103636/all-gpqa-scoring-views.json：124行是重评分视图非124运行，raw_generation_group用于去重。旧D10未完状态已过时。
- 资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/：D9/D11/D12 raw、盲提取、gold及来源。source/availability.md的D4缺失状态已过时。
- 资产/报告/phase11/gate-d13-d10-addendum-20261022T041010Z/：D10完整1344及来源；注意whole输出字段与final_span诊断不同。
- 资产/数据/phase13/hpc_gpqa_history/20261103_d4_restored/：已恢复D4完整18×448；.planning/phase13/d4_current_comparison/20261103_remote/coverage.json及verification.json。
- 资产/报告/phase11/gate-d14-thinking2507-32768-20261028/；.planning/phase11/gate_d14_bundle_packed2_h20agi_20261027/independent-terminal-20261028T013253Z/raw-output-oss-manifest.json：完整1344精确OSS索引。
- 资产/报告/phase13/gpqa_full_score_20261103_full448/；.planning/phase13/gpqa_full_score/20261103_full448/；gpqa_partial_parse/20261103_snapshot/；gpqa_answer_audit/20261103_targeted/：旧prompt六组及复核。
- .planning/phase13/gpqa_retest_20261104/full/20261104T094719Z_r3/canonical_local_index.jsonl；.planning/phase13/gpqa_retest_score_20261108/20261108_gate_g/；资产/报告/phase13/gpqa_retest_score_20261108_gate_g_r2/：新prompt18组完整v1。
- src/tflt/loopscope/gpqa_final_choice.py及docs/gpqa_final_choice_hpc_runbook.md为可移植旧D13流程参考，不自动当本次统一规则。

## 交付和验收
新证据仅 .planning/phase13/gpqa_all_final_choice_20261110/<fresh>/；人读产物 资产/报告/phase13/gpqa_all_final_choice_20261110/。
1. inventory.csv：每原始运行/配置来源、预期N、可读raw、规则复用/重评状态、缺失具体位置。
2. REPORT.md与自包含可筛选HTML：主表只含统一v1，行=批次、配置；模型/预算/prompt/平台为分组元数据。列N/C/W/U/ACC=C/N、未决界限、对同批Native/同K Loop差值；配置名展开，不只C2/F3。无同批Loop不造对照。保留不同模型和prompt分组，不能把跨批差值当因果。独立附表放旧S2与新分变化，不混入主表。
3. summary.csv、逐题预测/封存/支持原文位置/复核来源/gold关联及配对gain-loss。主表每个配置一行，不只三组摘要，排序按批次和K/策略/强度。缺原文条目明确未重评，不能空值冒充0。
4. 最小必要验证：身份选项对齐、覆盖去重、N=C+W+U、CSV独立重算和配对恒等式、已复用预测直接一致性。不要重复全量运行审计，不新增显著性family或摘要值。
完成尽可能全部可访问数据，不停在脚手架/索引；无法获取的先精确报告规划，同时继续可用工作。终态GATE_H_FINAL_AUDIT发规划并确认可见送达，普通操作问题先报告规划不直接向用户停摆。无法投递写TERMINAL_DELIVERY_UNCONFIRMED。由规划验收，执行不判PASS，不开下一Gate。

## 2026-11-10 用户范围覆盖
用户明确“14阶段的先不用管”：Gate H本次仅Phase11/Phase13，排除Phase14三个训练终点，已有证据保留不删；报告/HTML/覆盖计数更新。不再要求Phase14来源补充。D4配置标签及D10区域规则修复仍待回交。

## 2026-11-10 规划修复决定
已接受r2配置名及Phase14排除修订；最终验收待同一评分问题修复。移除未闭合thinking自动U的额外门槛，对D10 501及D9 11/D14 4条统一匿名全文审阅（已有112条同规则证据可复用），并针对已闭合但无final承诺的实际受影响集合检查全文承诺；不重审无关条目。新预测先封存后gold，重算主表/配对；旧适配版仅附录。此为执行用户统一v1要求的原Gate修复，未授权新推理或Phase14。
