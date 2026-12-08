# Gate D：四组曲线与选窗比较

PHASE=13-2；GATE=D；EXECUTOR=01a1e648-4e86-7773-a110-e3606c09f92f；PLANNING_THREAD=01a1e477-3590-7042-ae01-13cb36a554ea；MODEL=gpt-6-astra；THINKING=medium。

按research-gate-orchestrator独立执行，读skill/protocol、AGENTS、control、contract_v1、plan、gate_c_acceptance及debug_reporting_policy。repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope，base=ac4c464f87d0c28abda9cbc479787006b33ea44e。绑定并收到启动消息后执行。仅本地CPU分析既有C结果，不重新推理、不提交GPU、不SSH/push、不读正式gold/outcome、不改旧dirty或C数据。

## 输入与冻结方法

入口gate_c/final/RECORD_INDEX.jsonl和FOUR_GROUP_VALIDATION.json，原始记录路径见索引；校准成员gate_a/data/membership_v2_logiqa256/calibration.jsonl。四组native/fused × eager/sdpa各366，P0各366、Panswer351/358/355/356，共同345。使用已有33边界全词表H/KL标量，无需重算模型概率。不能变anchor或以gold/正确性筛样，missing保留，无跨组填补/混合。

必须读取共享.planning/selector_rules/aggregate_common_turn_v3_absolute_rate.md，复用其v3.1数学定义，但本阶段输入/窗口/聚合以contract为准，绑定名P13_2_FULLVOCAB_WIDTH4_MACRO_V1。0-based半开宽4、start10..18共9窗；B_start→B_start+4。2000bootstrap、seed20261116、random.Random(seed).randrange；固定stratum内按canonical identity顺序有放回，联合复用H/K/全层/候选draw。MMLU14域等权，BBH4任务等权，GPQA/LogiQA等题权，合并4bench各1/4。共同集合位置及后端对照使用同draw。按原Q>0.5、max-t rate、联合分数、确定性tie-break及频率>=0.80规则，保留合法ABSTAIN。不能通过改阈值、样本、候选或规则强行选窗；空stratum标不可估计，不重新归一化。共享文件旧摘要绑定要求不适用，不引入内容hash。

## 输出

每组独立四bench及合并：P0全量、Panswer有效子集、组内共同集合P0/Panswer；同时四组共同集合345的配对视图，必要时使用已有pairwise集合做诊断且清楚标注分母。主窗来自各组各位置合并规则，bench结果用于解释。给出候选指标、排名、bootstrap频率、窗口或ABSTAIN及原因；所有结果不依赖正式outcome。

四组每组五张2×2主图，共20张：行P0/Panswer、列H/KL，四bench+宏平均；标明coverage、区间、候选窗和attention结构，保存可导出PNG/PDF及source-data，实际查看代表图与各类布局。补共同集合视图及简明四组比较表，区分位置、linear policy、full attention backend与覆盖组成差异。GPQA仅20题、部分仅10条Panswer，明确探索性；不同生成长度下不能直接从墙时推断速度因果。

主交付在.planning/phase13_2/gate_d/机器结果和报告入口；人类报告/图分别在/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/、资产/figures/phase13_2/。只新增专属selector分析代码/scripts/tests；保留已有dirty。所有项目文本编辑用apply_patch；按需小规模针对性数学/边界测试，不重跑C测试。可以复用旧selector实现但不能修改共享规则或旧历史实验。

报告清楚列四组两位置选窗一致/分歧以及共同集合敏感性；提出预算受控后续矩阵建议，不自行选择最终kernel/正式矩阵，不进入E。两位置同窗可建议去重，异窗或ABSTAIN如实交planning决定。Gate D的PASS只表示分析按冻结规则完成，合法ABSTAIN不构成工程失败。

## 权限与回报

允许至多3个有界本地实现/只读复核子agent，不嵌套、不代行Gate身份；executor负责整合/提交自己的专属代码。普通工程debug静默；真正科学歧义或新权限阻塞才中途报告。完成发送唯一GATE_D_FINAL_AUDIT至planning并保留投递成功回执，列branch/commit/dirty、关键命令测试、结果/图/数据路径及限制。不得自行PASS或进入E。低风险本地修复可自主，冻结规则变更返回planning。
