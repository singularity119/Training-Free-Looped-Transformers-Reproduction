# 第 14 阶段 Gate A 合同：MegaScience 灵境 CPU 数据准备

2026-11-04；用户已要求先执行 Gate A，当前按 [最新 handoff](loopscope_phase14_gate_a_handoff.md) 和 [control](loopscope_phase14_control.md) 的 exact 绑定获权。本文保留工作与验收定义，下方原提案字段由最新 handoff 的具体权限覆盖。科学/数据规则以 [合同 v1](loopscope_phase14_contract_v1.md) 第 2–3 节为唯一详细定义。

## 身份与准入

- Project/Phase/Gate：LoopScope / 14 / A。
- Planning：`01a1a694-bf18-72c1-b457-800c1c80cf38`。
- Executor：`01a1a6b2-475f-7731-a005-b285732e5e9d`；标题 `第14阶段-Gate A-LoopScope-MegaScience-CPU`，模型 `gpt-6-astra`，thinking=`low`。当前权限以 handoff 和 control 为准。
- 工作根：`/Users/singularity/Desktop/tflt_digai/tflt`，分支 `loopscope`。准备时读取 HEAD=`014cb577e387fde976bf9b649d066f3577686c9b`；这是规划快照，派发前重新核实实际 baseline 与 dirty。
- 准入：用户授权当前 Gate；规划绑定 exact executor 和完整 handoff；数据规则与真实 CPU 规格/额度/镜像/入口/持久化根明确。
- 创建消息必须要求实际读取 [research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 及同目录 `references/protocol.md`，不能仅依赖继承上下文。

## 目标与工作包

1. 在 Phase 14 新路径实现纯脚本源读取、筛选/模板、排重、split、长度统计与 verifier；本地只跑极小合成测试。
2. 核实灵境 CPU 的实际规格、官方可用镜像、非秘密身份/需求配置、代码入口及远端可写新前缀；提交参数来自当前 CLI/API，不照抄 GPU 字段假装 CPU SKU。
3. 在获权灵境 CPU 任务流式处理固定 revision；先 schema/全量交叉计数，再完整筛选/长度统计，生成共享候选与 dev/拟训练成员。无需 agent 查看任何真实文本。
4. 将完整数据和索引持久化，另起 verifier 从持久化成品回读，输出足够 A 验收和 B 预算决策的聚合统计。

明确非目标：模型训练/推理、GPU、GPQA gold/预测/历史得分、LLM/人工读题或判难、语义近重复体系、另找数据集、改旧 Phase 13 任务或实现训练 runtime。

## 待授权的最小操作范围

| 类别 | 拟允许 | 保持边界 |
|---|---|---|
| 本地文件 | 新 `src/tflt/loopscope/phase14_data.py`、`scripts/loopscope/phase14_data.py`、`tests/test_phase14_data.py`、`configs/loopscope/phase14/`、`docs/loopscope_phase14_data.md`，及本 Gate fresh 证据路径 | 规划 control/科学合同由 planning 修改；protected runtime 和全部历史结果只读 |
| Git | 本 Gate 文件的单目的提交；提交包按实际可用平台路径准备 | 不 reset/stash 他人 dirty、不改 main、不自动 push/改平台仓库权限 |
| 数据/网络 | 远端 CPU 下载固定 MegaScience 数据与固定 tokenizer metadata；脚本上传既有小型 gold-free 输入及当前 Gate 代码包到新前缀 | 不在 Mac 下载/保存大数据或模型权重；不读取 sealed/gold，不展示逐题内容 |
| CPU | 当前按操作补充1：本Gate所有未终态作业合计≤120CPU、0GPU；标准规格配套内存；每作业执行≤6h，允许有界并行 | 核实真实CPU SKU/镜像/权限，不臆造规格；取消旧排队任务须复查并确认终态后释放额度；不占GPU |
| 失败修复 | 同科学/路径/资源包络内低风险脚本、依赖、launcher、序列化修复，保留失败尝试后 fresh 重试 | 不重复提交受理身份不明的任务；不改数据/监督字段、排重阈值或资源上限自解问题 |

提案远端前缀见合同第 3 节；实际可写权和容器持久化方式必须核实后写入 exact handoff。临时容器目录不算交付。不要打印凭据或把原始记录带入异常日志。

每次灵境提交都附中文说明，示例：“为 LoopScope 第14阶段构建九组共用 MegaScience 理化生 SFT 数据；纯脚本筛选、Main448 精确题干排除和长度统计，输出远端数据、成员清单与汇总验收。”重提说明最小修复差异；没有 verified 描述字段时写 manifest，并随真实任务 ID 回报。

## 确定性验证接口与证据

下列是 executor 应实现的接口约定，当前尚不存在对应脚本，不将这些命令列作本次已通过检查。配置记录在本 Gate 的 fresh 本地小型证据目录；真实数据参数只指远端。

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase14_data.py'
python3 scripts/loopscope/phase14_data.py inspect --config <frozen_config> --summary-only
python3 scripts/loopscope/phase14_data.py build --config <frozen_config> --summary-only
python3 scripts/loopscope/phase14_data.py verify --config <frozen_config> --from-persisted-output --summary-only
```

`inspect/build/verify` 真实数据命令只在灵境 CPU 运行。合成测试仅覆盖会改变正常路径的事项：显式标签/非空字段、保留数学/否定/数值的规范化、完整题干命中、同选项不同题不误删、稳定行号/split、完整答案不截断、CE mask 和日志不输出文本。没有广泛对抗矩阵或重复全仓测试要求。

必须交付：实际版本/代码与配置、命令/退出码、真实 task/job ID、CPU/内存/耗时、远端持久化路径、独立回读结果，以及原始→有效字段→排重→长度→train/dev 的分层计数；dev/train 规范化题干交集为零、Main448 规则命中与 remaining 检测结果、监督 token 分布和拟正式预算成本输入。只报告本脚本覆盖的排重范围，不声称语义零污染。

## 验收、敏捷预算与终态

- 最小实现：单一数据 producer + 独立成品 verifier + 小型配置；不构建通用数据平台。
- 最早真实证据：合成关键检查通过后，在灵境 CPU 读取固定源 schema/交叉计数；无需等训练 runtime。
- 停止加固：来源、筛选守恒、split/mask、持久化回读四项闭合即可交付；可疑语义质量作为已披露限制，不临时要求逐题审阅。
- 执行验证：完整计数与脚本检查由 executor 完成。规划验收只核对 1）版本和交叉计数；2）无正文泄露且 split/预算守恒；3）独立远端回读成功及资源边界。
- 最多 3 个有界子代理，仅代码/配置/聚合证据，不读题、不独立提交、不再委派、不跨 Gate。
- 低风险 executor 工程循环在既有 envelope 内持续；审计返修通常一次合并材料性问题。数据/科学选择、越权或无可进展安全路径才上报 Gate BLOCK。
- 真 job 出现后由 exact executor 持有一个安静后台监控，终态恢复 executor 验证；不让 planning 轮询。监控不授权重提。
- 完成后向本 planning 发送唯一 `GATE_A_FINAL_AUDIT`；材料性无法继续时 `BLOCK`。保留可见送达确认，失败时输出 `TERMINAL_DELIVERY_UNCONFIRMED` 备用包。executor 不自行 PASS，不进入 B。
