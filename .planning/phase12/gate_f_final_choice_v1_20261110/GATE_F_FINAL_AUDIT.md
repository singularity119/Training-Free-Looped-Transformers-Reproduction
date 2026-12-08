# GATE_F_FINAL_AUDIT

Project/phase: LoopScope Phase12  
Gate: F_FINAL_CHOICE_V1_RESCORE  
Execution thread: 01a19744-72df-74f0-a538-38bf02592fcd  
Planning/audit thread: 01a1774a-a09f-7100-834a-6aa8a756f91d  
Result: AUDIT_REQUESTED  
Delivery: TERMINAL_DELIVERY_UNCONFIRMED. 本包保存在执行聊天与共享目录，未跨聊天发送。

授权以最新用户范围修正为准。AIME、ZebraLogic、SuperGPQA 三套 v1 事后重评，共 11,200 条和 15 组。AutoLogi、LiveCodeBench 复用此前验收的 5,835 条和 10 组，保留 31 条 I 与原有数学界。最终 25 组、17,035 条分母闭合，392 条 U 和 31 条 I 互斥。有 I 的主 accuracy 保持 null。计算交付完成，结构化字段 `complete=false` 表示仍有 31 条评分异常。请求规划依据最新范围验收。

同一 Qwen3-4B-Instruct-2507 面板的既有原文与题序。预测封存前未打开本轮目标、旧逐题判分或旧提取用于选择；历史聚合结果已知。三套全部经过同一脚本检出。助手对主报告范围内 14 条去组别、无目标的记录作语义复核，3 条改变自动决定。与旧检出有 1,673 条预测差异，逐条更正含 1,858 条预测、计分状态或复核变化。完整判据、旧新数值、纯自动及复核差异和数学界均在报告。AIME 按 30×8 响应均值。无跨基准池化、推理或新增显著性 family。

三套 v1 的 12 个 loop 点估计均低于 Native。SuperGPQA LoopK3 从 +0.20 pp 变为 −0.70 pp。20 个比较的完整分母数学界中，16 个严格负，AIME LoopK2 上界为 0，AIME LoopK3、SuperGPQA LoopK3 与 F3 跨 0。历史两代码基准的 31 条 I 单独不能翻转任一比较方向。

## 范围变更前的运行

初始授权曾覆盖代码类，自动扫描和初版预测封存包含全部 17,035 条。初版 27 条复核和 6 条改判含随后排除的代码题。CPU 任务 5051763 / job4473864 在真实隔离 probe 阶段退出，节点的 `/proc/self/status` 缺 `NoNewPrivs` 字段。可信 probe 显示 `candidate_executed=false`、`private_payload_decoded=false`。第一次提交字符串比较也把 1,313 条 AutoLogi 集合的显示顺序差异标为变化，首次任务在候选执行前停止。重试包直接读回同一个内核 NoNewPrivs 限制，并按等价的原生类型复用旧判分。未修改仓库历史 namespace 实现或资源限制。

重试任务 5051794 / job4473894 在范围修正到达前已受理，读回为 NEW。用户随后明确“以及提交了就让他跑吧”，本任务照此保留。任何新代码类检出或这两个任务的分数均不参与本报告。云端旧结果与各尝试的证据原样保留。

首次云路径 `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_f/final_choice_v1_20261110/`，重试同前缀 `final_choice_v1_20261110_r2/`。提交回执和实际 argv 分别见本目录和 `attempt2/` 的 `receipt.json`、`submit_command.json`。失败的 `terminal.json` 与 `attempt1_isolation_probe.json` 留证。

## 工件与验证

中文报告根 `/Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_f_final_choice_v1_20261110/`，包含 `REPORT.md`、`summary.json`、`逐条更正.jsonl`。旧两套代码口径来自 `/Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_f_20261101T1400/combined_summary.json`。

原始覆盖清单、封存预测、`review.json`、`semantic_review_evidence.jsonl` 和脚本保存在本 Gate 目录。最终报告运行 `PYTHONPATH=src python3 .planning/phase12/gate_f_final_choice_v1_20261110/report.py`，退出 0。`prepare.py` 的 `final_automatic` 及 `seal.py` 均退出 0。`score.py --mode pure` 完成 11,200 条，退出 0。合成边界验证覆盖明确修正、同一承诺标签文本冲突、截断、数学整数、集合和复用判分。`py_compile`、`git diff --check` 通过。最早自动扫描试跑的 Python 3.9 类型注解和不可哈希字面量异常已在正式盲检出前修正。

本轮只增 Gate 专属脚本与报告证据。执行基线和最终分支为 `loopscope`，HEAD `014cb577e387fde976bf9b649d066f3577686c9b`。旧预测、旧评分、控制文件和既有 tracked dirty 保留。规划验收前，本执行聊天不作 PASS 判定。
