# 第13-2阶段计划

2026-11-17最新执行顺序覆盖：第二窗[13,17)立即以h20_agi_large_16/16H20独立任务提交，与第一窗16A100并行；每窗分别准入、完成即落盘交付，不等另一窗。跨窗报告披露硬件差异，其他冻结矩阵保持。

2026-11-17用户指定后续：E统一native linear+SDPA，先[15,19)再[13,17)，每窗18×2143=38574，16A100/a100_agi_large_16顺序运行。E职责包含每窗独立生成/封存/评分/结果落盘，第一窗完成即交付并继续第二窗；原F单独首次评分划分由此覆盖，后续只做最终跨窗汇总与阶段综合审计。D ABSTAIN不改写为selector成功。

2026-11-17用户扩展：C先完成native/fused × eager，再采native/fused × sdpa，保持其他配置。C四组采集完成验收后，D统一对四组独立选窗与比较；每组366，不提前开放正式评测。C执行线程不变，各波两路各8A100/a100_agi_large_16。

目标：用户指定 OSS Qwen3.5-4B 在四 benchmark 上进行模型扩增；先比较同一 Native 轨迹的 P0/Panswer 全词表 entropy/KL 选窗，再冻结有限循环/谱干预矩阵，评测并总结。不得宣称旧15:18为新模型选中窗口。

2026-11-17用户要求debug仅Gate终态回报；当前及后续handoff须应用loopscope_phase13_2_debug_reporting_policy.md。普通工程修复在exact授权内由executor自主推进，不逐attempt汇报或请示；只有材料性新决定/权限或真正BLOCK才中途报告。

权威状态只在 control；科学定义在 contract_v1；方向来源是外层资产/报告/phase13/qwen35_4b_expansion_plan_20261116/实验方案.md，草案中的18组不是已冻结授权。

| Gate | 标题主题 | 工作及出口 | 准入 |
|---|---|---|---|
| A | Hybrid-Adapter-and-Data | 独立混合模型适配、校准合同、成员清单、CPU验证、环境/资源建议 | 已获规划派发授权 |
| B | Dual-Probe-Preflight | 真实权重加载、缓存事务、P0/Panswer增量路径与终层投影验证、代表性成本/显存测量 | A PASS且具体资源获权 |
| C | Calibration-Acquisition | native/fused各366条及双位置轨迹；先长资源准入，记录缺失与覆盖 | B PASS且数据/解析合同冻结 |
| D | Curves-and-Window-Freeze | 每路线五张2×2图，共同集合位置/路线配对、排名/稳定性/ABSTAIN；封存结果与后续矩阵 | C PASS |
| E | Frozen-Outcome | 通过同路径预检后四bench冻结矩阵生成、完整性闭合与封存 | D PASS，矩阵/评分/资源已冻结 |
| F | Scoring-and-Conclusion | 统一评分、配对统计、复用旧预测比较、阶段报告 | E PASS；规划随后一次综合审计 |

canonical title为 `第13-2阶段-Gate <ID>-LoopScope-<主题>`。每Gate新独立聊天。2026-11-17用户最新指定后续新建执行线程使用gpt-6-astra/medium，已经创建的线程不变（A/B原Astra/high）。当前绑定只以control为准。通过后继续派发可准入Gate，不跨Gate复用executor。

资源规则（2026-11-17参数澄清）：预检/小批量用默认小卡池、1–4张A100，必须省略--quota_project，不能传default；全量显式quota_project=a100_agi_large_16、16张A100。这是用户持续授权，具体实例/并发/输出/重试由当前Gate handoff绑定；无需重复请求这一范围内常规资源批准。卡数是总GPU数，正式packing须有相应真实测量证据。当前身份与进展只看control，表中阶段规划不授予跨Gate执行权。

D后的矩阵决策在任何正式outcome前完成：主分析优先fixed_t0，普通Loop和Native为对照，current_t/A/B若保留须作为明确历史对照，不能改定义沿用旧名。两位置同窗则去重；异窗需要预算受控的显式比较合同，不自动翻倍18组；双ABSTAIN不强挑最高分窗，向用户提出科学分支。正式样本预计2143/配置，以A成员闭合为准。科学选择不能由executor自行决定。

验收分工：executor做实现和针对性工程验证；规划每Gate直查1–3项关键事实；阶段末复用已验收证据做一次综合审计。Agility budget：A最小独立adapter与manifest；B最早真实预检；通过关键路径后立即采集，不建通用框架、不重复全套测试或旧Gate审计。

输出：机器证据在phase13_2专属write-once目录，代码在专属模块；人类报告在外层资产/报告/phase13_2，图/source-data在外层资产/figures/phase13_2。正常生成产物不提交Git。云仓库入口如需使用，固定阿里hxt-tflt，实际执行包另行明确；不将整个项目上传占位分支。
