> 2026-11-24：[第十五阶段 LoopScope-Router](phase15/router/control.md)。第十四阶段为[谱正则训练](phase14/loopscope_phase14_control.md)。

> 2026-11-04：新增 [Phase14规划入口](phase14/loopscope_phase14_control.md) / [阶段计划](phase14/loopscope_phase14_plan.md) / [合同 v1](phase14/loopscope_phase14_contract_v1.md)。当前已派发 [Gate A 数据准备](phase14/loopscope_phase14_gate_a_handoff.md)，Astra/low、灵境 CPU；后续训练和评测 Gate 未授权。其他阶段仍按各自 control 管理。

> 2026-11-02：新增 [Phase13控制](phase13/loopscope_phase13_control.md) / [阶段计划](phase13/loopscope_phase13_plan.md)。谱间距与联合头部局部滤波开发实验；仅当前Gate获权，不继承其他阶段资源。

> 2026-10-26：新增并行独立 [Phase12控制](phase12/loopscope_phase12_control.md) / [阶段计划](phase12/loopscope_phase12_plan.md)。Phase11 D14保持其原控制与执行权；两阶段不共享资源授权。

> 2026-10-20入口：[Phase11 control](phase11/loopscope_phase11_control.md)／[D8 GPQA thinking](phase11/loopscope_phase11_gate_d8_handoff.md)／[D8接续说明](../docs/loopscope_phase11_d8.md)。D7保持[原独立绑定](phase11/loopscope_phase11_gate_d7_handoff.md)，不由D8接管。下方较早“当前”措辞为历史；精确权限以control和对应handoff为准。

> 2026-10-16：Gate D-6已PASS，5376记录及探索性统计已验收；无活动实验授权，等待用户讨论，MMLU-Pro暂停。见[验收](phase11/loopscope_phase11_gate_d6_acceptance.md)。下文当前措辞为历史。

> 2026-10-15当前执行入口：[Phase11 control](phase11/loopscope_phase11_control.md) / [Gate D-6 CoT与decode对照](phase11/loopscope_phase11_gate_d6_handoff.md)。D4/D5已PASS；D6仅GPQA12cells，MMLU-Pro暂停。下文为历史导航。

> 2026-10-14当前执行入口：[Phase11 control](phase11/loopscope_phase11_control.md) / [Gate D-5两次原样重复](phase11/loopscope_phase11_gate_d5_handoff.md)。此Gate限定重复第10/11阶段4B最优配置与对照，旧Gate均不重开，MMLU-Pro暂停。下文较早“当前”均为历史导航。

> 2026-10-02：第十阶段总体规划已建立：[Phase 10 plan](phase10/loopscope_phase10_plan.md) / [control](phase10/loopscope_phase10_control.md)。范围为指定三组配置、fixed_t0/lag1九档强度消融、MMLU与ARC-Challenge 25-shot；已获逐Gate推进授权，当前Gate身份及权限以Phase10 control为准。下文为历史导航与归档状态。

> 2026-09-24：Phase 9 A–D 主线已完成 47-cell panel，追加 Gate E 已完成 12 个逐轮方向 cell；当前无活动执行任务或新计算授权。逐题 Online-t0 与可切换的 fixed_t0/lag1 方向策略均以增量模块保留，第八阶段实现未覆盖。以 [Phase 9 control](phase9/loopscope_phase9_control.md) 和 [Gate E 验收](phase9/loopscope_phase9_gate_e_acceptance.md) 为准；中文报告位于 Git 仓库外层 `资产/报告/phase9/`。

> 最新结果（2026-09-10）：G的4B15–18窗口9配置已PASS，累计47唯一配置；各谱配对无可靠增益。完整表见docs/loopscope_phase8.md及外层资产/报告/phase8/LoopScope_Phase8_增量实验总结.md。当前无新计算授权、所有timer关闭；F仅终态交付收尾。

> 2026-09-09结果更新：E已PASS；F的36配置统一分析已生成、7作业已完成，planning正在完成终态验收。E K3两项Holm未显著；F t0−t1与t0−Loop两组12项Holm均未显著。人类新增总报告：外层资产/报告/phase8/LoopScope_Phase8_增量实验总结.md。下方旧状态为历史。

> 2026-09-08：新增 [Gate F t0共享方向计划](phase8/loopscope_phase8_gate_f_handoff.md)，两模型各两窗 K2/3/4；当前仅独立准备，E验收后由planning放行运行。动态权限以control为准。

# LoopScope planning 索引

这里保存随 Git 同步的阶段控制、冻结合同、Gate handoff、修订补充与审计记录。
新任务先读 [PROJECT_MEMORY.md](../PROJECT_MEMORY.md)，再按问题检索这里的原始依据。
新设备操作见 [接续说明](../docs/new_device_handoff.md)。

## 当前控制入口

当前阶段入口是 [Phase 11 control](phase11/loopscope_phase11_control.md)。D7与D8分别由各自独立executor负责；开始任何操作前核对该Gate的exact绑定、handoff和现存job，不能从阶段编号或历史记录推断权限。
D8接续机器绑定见 [replacement execution](phase11/gate_d8_replacement_execution.json)，运行说明见 [D8 runbook](../docs/loopscope_phase11_d8.md)。

历史Phase 9主线和追加Gate E均已完成：[总体计划](phase9/loopscope_phase9_plan.md) / [科学合同](phase9/loopscope_phase9_contract_v2.md) / [Gate E合同](phase9/loopscope_phase9_gate_e_lag1_contract.md) / [runbook](../docs/loopscope_phase9_gate_e.md)。历史control/handoff不授予新实验权限。

## 阶段和方法索引

| 目录 | 记录范围 | 控制文件 | 执行说明 |
| --- | --- | --- | --- |
| `phase1/` | 初始 Qwen3-1.7B × MMLU grid 与工作区治理 | [control](phase1/loopscope_phase1_control.md) | [runbook](../docs/loopscope_phase1.md) |
| `phase2/` | refinement/NCA 机制与 fixed-horizon 补充 | [control](phase2/loopscope_phase2_control.md) | [runbook](../docs/loopscope_phase2.md) |
| `phase3/` | 选窗回收、blind completion、variable-width 与补充实验 | [control](phase3/loopscope_phase3_control.md) | [runbook](../docs/loopscope_phase3.md) |
| `phase4/` | MMLU-Pro prefix full-vocabulary selector 与 CoT outcome | [control](phase4/loopscope_phase4_control.md) | [runbook](../docs/loopscope_phase4.md) |
| `phase5/` | Qwen3-4B-Base 尺度迁移、选窗规则和几何诊断 | [control](phase5/loopscope_phase5_control.md) | [runbook](../docs/loopscope_phase5.md) |
| `phase6/` | 已终止 MMLU-Pro 分支、MMLU 0/5-shot、V3 与五-cell outcome | [control](phase6/loopscope_phase6_control.md) | [runbook](../docs/loopscope_phase6.md) |
| `phase7/` | 三种 Base 架构、V3.1 与 Gate E/F outcome | [control](phase7/loopscope_phase7_control.md) | [runbook](../docs/loopscope_phase7.md) |
| `phase8/` | 双 Base 模型四窗口的谱软衰减与配对 acc | [control](phase8/loopscope_phase8_control.md) | [阶段报告](../docs/loopscope_phase8.md) / [总体计划](phase8/loopscope_phase8_plan.md) |
| `phase9/` | 逐题在线主方向与逐轮方向更新；主线及 Gate E 已完成 | [control](phase9/loopscope_phase9_control.md) | [Gate E runbook](../docs/loopscope_phase9_gate_e.md) / [总体计划](phase9/loopscope_phase9_plan.md) |
| `phase10/` | 4B Base模型的方向策略与强度实验 | [control](phase10/loopscope_phase10_control.md) | [总体计划](phase10/loopscope_phase10_plan.md) |
| `phase11/` | Qwen3-4B Instruct评测及独立D7 MMLU-Pro、D8 GPQA thinking增量 | [control](phase11/loopscope_phase11_control.md) | [总体计划](phase11/loopscope_phase11_plan.md) / [D8 runbook](../docs/loopscope_phase11_d8.md) |
| `selector_rules/` | 跨阶段版本化方法定义；不授予实验权限 | [规则索引](selector_rules/README.md) | [V3.1.0](selector_rules/aggregate_common_turn_v3_absolute_rate.md) |

最近的终态依据：

- [Phase 9 主线终审](phase9/loopscope_phase9_gate_d_and_phase_final_audit.md)
- [Phase 9 Gate E 验收](phase9/loopscope_phase9_gate_e_acceptance.md)
- [Gate D V3.1 审计](phase7/loopscope_phase7_gate_d_audit_decision_pass_20260815.md)
- [Gate E 审计](phase7/loopscope_phase7_gate_e_and_phase_audit_pass_20260816.md)
- [Gate F 与阶段重新终审](phase7/loopscope_phase7_gate_f_and_phase_reclose_audit_pass_20260816.md)

## 原文保留和路径解释

2026-09-02 将外层 `.planning` 目录迁入 Git 根，保留各阶段原始文件名与原文。
唯一真实副本位于 `<repo>/.planning/`；旧设备 `<repo>/../.planning` 是指向它的兼容链接。
原 `AGENTS.md` 未修改，所以新设备也需要按接续说明建立该链接。

根目录原有的 50 个 `loopscope_phase*` 短路径软链接已于 2026-09-02 清理。
现在根目录保留本索引、`phase1/` 至 `phase9/` 和 `selector_rules/`；实际历史文档没有删除。
所有新引用和程序入口使用 `phaseN/` 下的规范路径。

历史正文中的路径以当时工作区为基准，不能一律按当前 Markdown 所在目录拼接：

| 原文写法 | 迁移后的查找方式 |
| --- | --- |
| `.planning/phaseN/...` | 相对 Git 根查找 `.planning/phaseN/...` |
| `.planning/loopscope_phaseN_...` | 旧链接已删除；按文件名中的阶段号查找 `phaseN/loopscope_phaseN_...` |
| `../loopscope-tflt/AGENTS.md`、`loopscope-tflt/docs/...` | 对应当前 Git 根的 `AGENTS.md`、`docs/...` |
| 历史 control 中 `./loopscope_phaseN_control.md` | 查找对应 `phaseN/loopscope_phaseN_control.md` |
| `/Users/huangxutao/...` | 旧设备 provenance；本地仓库路径映射到当前 checkout，不能照抄为新设备命令 |
| `资产/...` | Git 根的外层独立人类交付目录；未纳入本仓库 |
| `/hpc2hdd/...` | 保留原始远端工件路径；使用前核对现场，不为目录整齐而迁移 |

为保留已冻结历史，迁移没有批量重写 control/contract/handoff 内的路径、线程 ID、命令、方法或结果。
若旧文档标题/段落的状态与当前 control 顶部不同，按阶段时间线和最后的终态审计理解。

## 更新规则

- 只在 Gate 决策、执行身份、实验配方或权限变化时更新相应 control。
- 新阶段使用新的阶段目录和明确合同，不把旧 Gate 重新标成活动。
- 方法版本已冻结时，科学变更新增版本，不追溯覆盖原实例。
- `PROJECT_MEMORY.md` 保留关键结论和证据链接；这里保留可检索的详细历史。
- 不追加逐工具调用日志，不提交凭据、原始聊天、模型、数据或完整运行输出。


2026-09-08 current override: user explicitly authorized E/F concurrent execution. Gate F full execution is now active; preceding preparation-only restrictions are superseded. See Phase8 control and Gate F handoff.


2026-09-09追加Gate G：Qwen3-4B-Base15–18层（B15→B19），K2/3/4各跑Loop/t1/t0共9新配置，alpha1/cachefirst/BF16/rank1/lambda0.5不变。新拟合3份t1和1份跨K共享t0；Native复用。当前授权与执行入口见Phase8 control及gate_g_handoff，实验尚未完成。


2026-09-10：Gate G已PASS，4B15–18窗口9完整配置无可靠谱衰减增益；普通Loop K2=73.6932%，高于Native仅描述。新增报告见外层资产/报告/phase8/gate_g；G执行权限关闭、timer继续关闭。F终态交付收尾待单独完成。

Phase14最新：Gate B PASS；Gate C FULL CE全train124619/1epoch已授权并独立绑定，当前入口[control](phase14/loopscope_phase14_control.md)，[C handoff](phase14/loopscope_phase14_gate_c_full_ce_handoff.md)。其他正式组及D未派发。
