COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=E
EXECUTOR=01a17b0a-5c3d-75b0-8d9c-0dfee59ae746
CANONICAL_TITLE=第12阶段-Gate E-LoopScope-中途准确率分析
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
STATE=AUTHORIZED_EXECUTION_GO

必须实际完整读取 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 及references/protocol.md、AGENTS、control、contract_v1、本handoff。用户明确“计算一下acc”并追加“或者报告规划线程让gate e来做”（planning直接核实人类消息01a17b09-4cf5-7ae0-86d9-056ad71b858f）。本Gate为明确授权的并行中途评分分支，不承担C推理或D最终统计；用户授权协议回送planning，完成主动send_message_to_thread并保存成功确认。只有planning可判PASS。

## 准入及权限
repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope，当前起点061a7213cb5e69708b6caf8a3a3adee07df2ad41，保护并行C/D14所有dirty及提交。C已恢复c1的16123成功记录，当前C2继续补26792missing。E只处理c1固定已恢复集合，不读取新C2outcome；本次覆盖旧全量42915封存前不得gold、仅D评分限制。C提前评分例外的责任全部转移E，C无gold访问权。
先读 .planning/phase12/gate_c_recovery_c1_20261027_r1/{recovery.json,successful_pairs.json,missing.json}及gate_c_recover_c1_20261027.py；读取旧raw仅 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/c1_20261026T154500Z/runs/worker-00..15/records.jsonl。可用已完整回读本地副本，直接核身份与逐条成功集合；不重复昂贵下载。每条extraction字段在推理时盲生成，复用冻结提取而非根据gold重提取。
先在独立fresh PARTIAL_INTERIM侧文件封存全部16123原有extraction及identity/cell/状态，记录来源/规则/完整membership和时间。封存前不得读取gold；不能伪造phasefullseal，不削弱原全量门。
完成本次部分封存后，允许读取data/gate_a_20261026T0910Z/scoring/{logiqa2,math500,bbh}_gold.jsonl，或已发布一致本地gold副本，限定身份join。仅用src/tflt/loopscope/phase12_scoring.py::score及contract_v1冻结实现。现成CPU环境 /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python，MathVerify0.9.0及相关依赖已核；验证实际版本后复用。标准库/独立CPU并行可用，Math每题spawn15s包络不删。不得gold-aware改parser/选项/答案/分母/timeout；如真实工程缺口影响评分，先报planning最小证据，不自改科学。

## 报告边界
LogiQA每cell1572、MATH每cell500为完整五组，可报N/正确数/accuracy及四项配对描述性百分点差；本次不提前12项Holm或最终显著性。BBH各cell Native1154/LoopK2 1154/C2 1153/LoopK3 1152/F3 1150，合计5763；必须标PARTIAL_INTERIM、实际分母和逐task覆盖，不是6511完整BBH。各cell集合不同，不能直接将各自accuracy差当方法收益；如展示配对delta，只在各比较共同identity交集，列intersection N及描述性选择限制。不将缺失任务记0或缩套件macro冒充全BBH。
全部parsefail/歧义/截断仍在分母；报告这些计数与生成长度。保留原生重复/标签冲突；无gold解析结果时显式报错，不删除。结果表五组全部展示正零负，不选择best候选。中途解封由用户请求，应明确注明；不据结果变更推理、候选、提示、预算或继续运行决定。
输出用户可读报告与逐题评分依据/表格到 /Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_e_<fresh-attempt>/；机器证据 .planning/phase12/gate_e_<fresh-attempt>/。每benchmark结果分开，不跨数据集拼总acc。

## 实现和敏捷预算
只需新增独立partial sidecar/script，优先直接调用现scorer；允许新增scripts/loopscope/*phase12*partial*、tests/test_phase12*partial*、docs/loopscope_phase12_partial.md及本Gate证据。现数值/评分核心、C worker/launcher、control/plan/contract/handoff均只读。允许本Gate单目的本地Git提交，仅stage自己的文件；无需push。数据/预测/gold/结果不提交仓库。无GPU/作业/监控变更、无HPC/SSH/VPN/浏览器UI、无OSS覆盖/ACL/删除；OSS只读。最多3个并发有界CPU/只读子agent，不可Git整合/远端写/终态/再委派，主executor负责整合。
最小检查=16123 membership、先封存再gold、已冻结scorer一个合成端到端case、所有分母与计分状态加总；随后立即评分交付，不全仓测试或新框架。纯工程低风险修复不限但不得改评分语义；针对性复验停止于材料问题闭合。规划验收核对1–3决定性事实，不重复整套评分。

终态唯一GATE_E_FINAL_AUDIT（真正科学/权限阻碍才BLOCK），含exact身份/起止Git/dirty、变动/命令退出码、部分封存与gold顺序、完整五组正确数/分母、BBH逐task覆盖、版本/超时/失败、报告路径、限制和未做项。主动送planning并确认，失败标TERMINAL_DELIVERY_UNCONFIRMED。不得给C发成绩改变运行；E完成不代表C/D或阶段完成。
