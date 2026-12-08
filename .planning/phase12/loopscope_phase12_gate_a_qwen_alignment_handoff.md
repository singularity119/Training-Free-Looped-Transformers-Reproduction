# Gate A 五基准提示与rollout对齐Qwen报告
Date=2026-10-27
STATE=AUTHORIZED_EXECUTION_GO
EXECUTOR=01a1774f-378d-71b2-94bf-2e20e43cd776
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d

用户直接要求五bench有关于提示和rollout次数的对齐Qwen报告。恢复原A，限准备修订，不启动推理/评分outcome/GPU/调度。原数据准备PASS有效，C/D不变。用户SuperGPQA目标为既有GPQA收益迁移；对齐提示和次数不意味着更换当前候选模型为Base或冒称复现官方成绩。

核查Qwen3 Technical Report https://arxiv.org/html/2505.09388v1 的3.3与4.6、附录及必要官方代码。逐套AutoLogi、AIME2025、ZebraLogic、LiveCodeBench v5、SuperGPQA核实精确prompt/shot/roles、每题独立生成次数n、聚合口径；每项给官方原文定位或固定代码证据。报告明确AIME每年I+II共30题、每题64次并平均accuracy，采用此准备为n=64，非pass@64或投票；SuperGPQA在Base评测为5-shot CoT，对齐5-shot CoT，但原生作者5例是否与Qwen相同需核实；不得把后训练采样设定自动移植到Base评测。

其他三套次数未明确则标NOT_REPORTED/UNVERIFIED，不推断n=1。尤其第4.6节up to eight independent reasoning attempts要核对语义指代是否CodeForces，不泛化到LCB。LCB thinking提示移除只输出程序限制与non-thinking官方提示分别记录；不能替未来模型选模式。Auto/Zebra报告不公开精确提示时给当前作者模板与Qwen精确模板未确认的区别。同时记录与prompt/rollout有关的报告temperature/top_p/top_k/presence penalty/输出上限（通用32768，AIME38912）的适用范围，作为待后续正式合同选择的reference，不自动改当前C8192greedy。

产出紧凑五套对齐表（报告事实/当前准备/本轮修订/未确认）、机器可读generation proposal、物化已证实的prompt修订；原包只读保留，新revision目录仅增量或新包。对Super采用与测试零重叠的作者原生5-shot CoT作为可实施准备，只有证据足够才称Qwen同模板；如作者5例不含CoT或与报告不符不得自造gold解题，报告最少待决并继续其他项。AIME64个rollout索引/稳定ID规格即可，不生成预测。评分器不因本次授权擅改，均值/分母规范应明确；模型/候选/资源/seed尚不冻结。

沿原A所有路径、隔离、Git单目的commit不push、OSS仅fresh prefix写回读、无browser/HPC等边界；不覆盖旧验收工件，不改planning-owned文件。只对实改prompt/展开身份跑最少CPU验证，避免重审全部数据。写新报告到资产/报告/phase12/gate_a_qwen_alignment_<fresh>/及新证据.planning/phase12/gate_a_qwen_alignment_*。终态GATE_A_QWEN_ALIGNMENT_FINAL_AUDIT主动回送本planning并保留送达确认。聊天保持可见，不自行进入后续Gate。
