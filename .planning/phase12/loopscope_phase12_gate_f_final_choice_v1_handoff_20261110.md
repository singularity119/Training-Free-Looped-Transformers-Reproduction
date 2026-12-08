# Gate F 最终选择 v1 事后重评授权（2026-11-10）

COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
Executor=01a19744-72df-74f0-a538-38bf02592fcd
Planning=01a1774a-a09f-7100-834a-6aa8a756f91d
State=AUTHORIZED_EXECUTION_GO

用户要求“让gate f按照13阶段的 最终选择v1 答案检出标准重新衡量一下五个测评的结果”。原 Gate F 同一 executor 承担追加重评。实际读取 research-gate-orchestrator SKILL.md 及 references/protocol.md、AGENTS 与本补充。旧封存和旧结论保留；本补充覆盖旧禁止重新提取及纯脚本禁止人工裁定的限制，仅限按指定 v1 进行可追溯答案提取复核。

权威规则：/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/明确最终选择与统计口径_v1.md。完整固定五基准 AutoLogi、AIME、ZebraLogic、LiveCodeBench、SuperGPQA × Native/LoopK2/C2/LoopK3/F3；每组1000/240/1000/167/1000，共17035。复用已有raw，不重新推理、不改题集模型解码配置。先遮蔽gold及旧正确性，统一检查全部输出的最终明确承诺，保存预测后评分；历史已见结果，标明事后分析。不得只恢复可能正确的失败行，不能机械最后字母、猜答案或补代码；争议保留U，人工范围与原文位置可追溯。给五种原生答案类型明确适用规则；答案检出改变不改变整数EM、grid约束、代码测试或作者验证器的正确性定义。

复用旧有效逐题评分；对改变的代码提取仅在原已验证linux_namespace_v1 CPU隔离环境执行，必要的原范围云CPU评分获准，不在宿主执行候选或private pickle。原31条评分异常单列I，不混为语义U、不擅自改error-as-zero或补作者函数；存在I时保留主accuracy incomplete与全分母界，另列v1语义未决统计。无I时N=C+W+U、ACC=C/N、界[C/N,(C+U)/N]；有I时N=C+W+U+I，解释完整数学范围及已知计数。AIME保持30题×8响应均值，不作pass@8。

交付完整25组表：N/C/W/U/I、解析数、旧严格结果、新结果、变化、各loop相对Native、未决及异常影响；另存逐题前后更正与原因、纯自动/复核差异。不得跨基准池化或新增挑选显著性family。新工件用fresh phase12目录，中文报告放外层资产/报告/phase12，保留全部旧工件和他人dirty。完成后提供GATE_F_FINAL_AUDIT及直接证据，申请规划验收；不自判PASS、不进入新Gate。向规划发送消息需遵循工具对人类直接授权的要求，无可用授权则在当前执行聊天交付完整终态并标明未回送。


## 用户最新范围修正：代码基准直接复用（2026-11-10）
用户明确“代码类题之前做过结果验收……不用重解析”。本条覆盖上文代码重新提取及必要CPU评分授权：AutoLogi和LiveCodeBench仅复用历史已验收提取与评分，不重新解析、不重跑代码测试、不提交相关CPU评分作业；原31条I及有限界结果保留。本轮只对AIME、ZebraLogic、SuperGPQA五组已有输出按最终选择v1重新提取和评分。最终25组表区分历史复用与本轮重评，不把复用说成新验证。
