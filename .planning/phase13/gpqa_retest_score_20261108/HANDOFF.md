# Gate G — GPQA18明确最终选择评分

COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=G
CANONICAL_TITLE=第13阶段-Gate G-LoopScope-GPQA18评分
EXECUTOR=01a1b6d8-db6b-78e1-8839-65a4d1e6f1ba
PLANNING=01a19b71-a6dc-7bb1-aaba-c3e385861a4c
RESULT_DESTINATION=01a1a5b4-5753-7d22-b9a4-3595933fa33e
MODEL=gpt-6-astra
THINKING=low
STATUS=AUTHORIZED

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；实际读取skill及references/protocol.md。问题和常规权限报告规划，不重复向用户请求已授权的评分/文件/消息操作。若确需subagent，仅本Gate内有限、互不重叠的无gold答案复核或核验任务，最多3个同时活动；不得进一步委派，不独立Git整合/远端操作/发终态。独立executor仍是唯一整合和终态负责人。无需云监控或GPU。

## 授权与目标

规划直接读取Gate F聊天用户消息`01a1b6d6-d7eb-7262-a0ff-e76abed1d054`：2026-11-08“那就开始评分，把这次18组的准确率和对比结果拉出来”。用户在规划聊天又指定“gate g用astra low”，覆盖默认Sol/high。

Gate F已PASS且关闭。Gate G独立完成本地答案提取、预测封存、按既有sealed gold关联、18组固定448分母评分和中文报告；用户已授权跨聊天交接及本任务普通操作，不再询问同一许可。结果必须是本次formal4新prompt8064条，禁止拿11月3日旧六组表冒充本轮成绩。

## 冻结来源

仓库`/Users/singularity/Desktop/tflt_digai/tflt`、loopscope，当前来源基点014cb577及既有dirty和Gate E/F未提交增量。先核branch/dirty，不切换、不reset/stash、不commit/push。保持protected core、旧raw/parser/报告及原scored files只读。

已验收run：`.planning/phase13/gpqa_retest_20261104/full/20261104T094719Z_r3/`。
- `canonical_local_index.jsonl`：8064唯一(group,identity)，唯一当前raw入口。
- `terminal_readback/output/`：18组各448；`inputs/panel.jsonl`为实际题文、选项、prompt和input_ids。
- `planning_acceptance.md`、`planning_verification.json`、`final_audit.json`：复用采集核验，不重复27.78GB工程审计。
- 462截断和7602EOS全部保留；模型旧OSS，UNVERIFIED_OSS_COPY；环境cu121/Torch2.3.1/Transformers4.51.3，8A100×6worker。

唯一主规则参考：`/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/明确最终选择与统计口径_v1.md`。继承其最终承诺语义、预测先封存后gold及固定N原则；不机械复制旧15项显著性family。实现可参考`.planning/phase13/format_diagnosis/20261103_followup/diagnose.py`、`gpqa_partial_parse/20261103_snapshot/parse.py`、`gpqa_full_score/20261103_full448/{parse_new,seal,score}.py`，但不得直接运行其顶层旧数据处理，不继承旧预测，不沿用会把U+2028误拆记录的JSONL读取。

## 提取与封存

先在本Gate输出目录保存规则绑定及最小合成检查；规则已在生成前计划采用，但本分析不是新抽样的独立盲实验，历史gold/结果已有他人查看，须披露。

按实际输出的最后完成且未撤回的明确承诺判定A/B/C/D。Final answer、Markdown、boxed、裸字母、自然语言及无需额外解题且唯一匹配实际选项的答案文本按同一v1语义处理。推理提及、否定、条件、未解决冲突、同一承诺标签/文本冲突均不当答案；不能机械取全文最后一个字母或猜题。截断前完成清楚最终承诺且之后未撤回可接受；EOS也不保证完成。没有完整明确答案保持U。

自动明确例与人工裁定分开记录。对所有未决/冲突/不符合安全自动条件的候选做无gold复核；不要只人工看某组或可能提高成绩的题。人工视图隐藏group/identity/gold/旧correctness，只给实际选项、完整输出及必要截断标志；保留稳定review_id映射供封存后追溯。可先看末段，若判定依赖更早上下文必须读全文；不声称逐字人工审阅全部8064条。不要用gold或外部模型答题决定预测；外部API/LLM调用不在权限内。

每条预测保存identity/group/source_index/raw_path、predicted_letter或null、自动/人工来源、支持原文与位置、未决理由、截断标志、规则版本。完整8064条预测及复核结果封存并写明时间后，才首次读取本Gate gold。不通过看分数调整规则或再挑答案。既有规则实现正常路径错误可无gold定向修复，保留修订记录；已见gold后若发现材料性错误先报告规划，不静默重调。

## Gold与计分

预测封存后授权读取已有本地exact448 gold：`/Users/singularity/Desktop/tflt_digai/资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl`。以完整identity关联，核source_index、原shuffle20261008映射与实际选项；不在子集重洗、不凭旧短ID猜映射、不改变gold。封存前不得打开此文件或从option_source_indices重建gold。输入映射若出现材料性矛盾报告规划。

每组N=448，C正确、W明确错误、U未决，C+W+U=448。ACC=C/448；未决界限[C/448,(C+U)/448]，不是CI。462截断与未决不剔除、不重生成。可给自动-only来源敏感性（人工预测视作U且N仍448），但主表只有统一v1口径；不额外跑S2/harness或复评旧prompt来制造多套主成绩。

完整18组主表按原manifest顺序列N/C/W/U/ACC/未决界限/截断数、相对Native差值及相对匹配K普通Loop差值（百分点）。K2谱组及A/B/B-MN对LoopK2，K3谱组对LoopK3；Native匹配Loop列为不适用。LoopK2/LoopK3自身与Native比较。

配对gain/loss定义：target对reference错或U为gain，target错或U/reference对为loss；gain-loss必须等于C_target-C_reference。按同448 identity计算，并另给完整C/W/U 3×3表，避免把U混成确定W。至少提供所有干预组对匹配K的Loop，以及C2−LoopK2、A−C2、B−C2、B−B-MN、B-MN−C2；Native差值在主表。无需新增显著性检验、p值、CI或多重比较family。描述性排名不得称显著优于。

若为了回答加入旧prompt历史表，必须单列并写明prompt/环境/运行不同，不能混入本轮主表或把差值全部归因算子。优先完成当前18组结果，无需额外历史重评分。

## 输出与验收

所有新机器证据放`.planning/phase13/gpqa_retest_score_20261108/<fresh_run_id>/`；人类结果放外层`资产/报告/phase13/gpqa_retest_score_<fresh_run_id>/`。交付规则绑定、完整sealed预测、人工复核依据、gold关联来源/时间、8064逐题CSV/JSONL、18组summary、配对表/3×3、独立复算记录与中文报告。逐题CSV带原raw路径，足以定位每项判断。

最小验证：8064唯一pair、18组同448身份、预测封存先于gold关联、实际选项映射、C/W/U及paired gain/loss恒等式、raw与旧结果不改。可重新独立计算紧凑评分表，不重跑全量采集审计或GPU测试。区分自动解析/人工恢复/最终U数量及来源，不能把提取率称ACC。

允许本地CPU脚本、新证据文件、必要窄测试、最多3个无gold复核subagent；禁止新推理/GPU/云任务/SSH/OSS写入/下载权重/改raw/推送/Notion或其他外部报告发布。出现普通工程问题在本范围修复继续，不为实现细节停工。保持进度更新，完成整个评分报告，不停在脚本或初步解析。

完成发送唯一`GATE_G_FINAL_AUDIT`至规划`01a19b71-a6dc-7bb1-aaba-c3e385861a4c`，含18组结果摘要、路径、验证与边界，确认可见投递；工具不可用则明确TERMINAL_DELIVERY_UNCONFIRMED并提供本地包，不冒称送达。规划轻量验收后负责将可读结果回送原用户所在Gate F聊天`01a1a5b4-5753-7d22-b9a4-3595933fa33e`。Gate G不得自行判PASS或开启下一Gate，完成后保留聊天。
