# Gate D 全量评分统计
STATE=AUTHORIZED_EXECUTION_GO
EXECUTOR=01a17c95-fc98-7ac2-acdc-24e34a172537
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
CANONICAL_TITLE=第12阶段-Gate D-LoopScope-全量评分统计

原三基准C已PASS，读gate_c_acceptance及final_evidence。读research-gate-orchestrator skill/protocol、AGENTS、最新control、contract_v1、plan、gate_e_scoring_v2_amendment、gate_e_acceptance。v2用户中途看过v1后修订为主，v1敏感性完整保留；不冒称前瞻评分。新五bench及Qwen对齐资产不在本Gate范围。

输入：oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/c2_20261027T013308Z/sealed/phase_seal.json，同prefix三sealed jsonl及benchmark seals。共42915=1572*5+500*5+6511*5，BBH27完整任务；C1成功16123与C2缺失26792已闭合。不重跑模型，不改成功输出。可将结果下载外层资产供CPU评分，不下载模型。

先复用E已封存13623非数学v2决定与2500 MATH评分（必须按identity+cell与原文直接匹配，保持已验收结果），为新26792 BBH建立去gold/cell/旧score的匿名视图。新部分严格沿E v2最终承诺语义和原生答案域，先统一脚本安全筛选，只对冲突/无法确定承诺样本实际全文语义盲审；不要因长文本而全审，不解题或按gold修选择。不把v1提取状态当正确性。所有新决定保留精确span/理由/真实方法，pending=0和完整membership封存之后才读取新gold评分。读取E private join供身份连接不意味着允许审阅时暴露组别；不要把旧score带入审阅。Math保持final-box/MathVerify0.9.0既定超时，不切换E作者补充scorer。E后续author-method/clean-EM仅讨论评分敏感性，不替代主口径，也不要求新增全量补充评分。

评分输出逐题可追踪；LogiQA/MATH正确数/N/acc；BBH完整27任务等权macro为主，micro附列，每任务每组N/correct/acc完整。四项对比C2-Native、C2-LoopK2、F3-Native、F3-LoopK3，三bench共12单一Holm family双侧alpha.05。配对95%percentile bootstrap10000 seed20261026；BBH固定27任务、任务内配对重采样再macro。LogiQA/MATH exact McNemar；BBH任务内按题交换标签、macro delta、100000 Monte Carlo双侧置换加一修正seed20261027。CI为pointwise非同时。v1对照不能挑更有利口径；不得跨bench池化或per-task取最大。源重复/冲突保留，不删parsefail/截断；完整gold映射后不得改盲决定。科学/规则缺口报planning并继续独立事项。

最低充分CPU实现/合成检验，核配对方向/极端一致与不一致合成例、全成员/分母/v1-v2翻转加总。不要重复C全量token审计或通用工程硬化。允许最多3有界子agent帮助盲提取/统计模块，隔离gold和组别视图；不跨Gate、不再委派。外层资产/报告/phase12/gate_d_<fresh>/存人读报告及CSV/逐题、seal；机器证据.planning/phase12/gate_d_*；新增scripts/loopscope/phase12_full_*或同类D专属文件，不改数值core/C/followup/规划文件。保留共享dirty和外部HEAD，明确stage本Gate文件单目的本地commit不push。不生成摘要值。

报告整合C成本/token/截断/内存及限制，成本按16物理卡，用户waived预检非通过，模型UNVERIFIED_OSS_COPY。回答迁移是否成立、相对同K重复计算是否有增益、任务类型/格式截断解释（描述性）、科学论述与探索边界；完整呈现正零负结果。不要把中途评分恢复称模型进步。当前授权不含新GPU/调度/HPC/SSH/VPN/browser/模型推理或监控。

唯一GATE_D_FINAL_AUDIT或材料性BLOCK主动send_message_to_thread至planning并保留确认；用户此前已授权Gate终态协作。不能自行PASS或推进新bench；完成聊天保持可见。

## 用户在D直接修订新增评分方式（2026-10-27）
planning直接回读用户消息01a17c9d-0ef8-70d1-ad25-3b96e4be1526：新的这批全量结果仅仅用脚本匹配评分就行了。该要求优先于此前新增26792冲突样本人工语义审阅安排。新增26792全部只用确定性脚本提取，未匹配/冲突保留分母计错并分原因；不调用人工/LLM审阅、不用gold解决歧义。已产生少量新人工决定留历史证据但不进入主评分，也不作为逐条硬编码依据。脚本语义沿v2明确最终答案，先完整封存再gold。此前E验收13623非数学决定及2500MATH按原身份/原文复用不改。最终主报告必须明确旧部分script+semantic与新部分script-only的流程差异，不称全量统一人工语义口径，也不声称从未看过结果。冻结12项统计/全部分母不变；此指令不改五新bench Gate B任务或启动推理。
