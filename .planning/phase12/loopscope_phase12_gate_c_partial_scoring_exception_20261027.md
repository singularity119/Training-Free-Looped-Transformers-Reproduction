# Gate C 已恢复部分提前评分例外
EXECUTOR=01a178d6-056c-7992-9675-45cd06c8d6d0
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
2026-10-27，planning直接读取执行线程人类消息01a17b08-4c7d-7eb3-9a6f-df9480f6f8ce“计算一下acc”。该最新明确授权覆盖本次部分评分所需的原Gate C不得读gold、等待全42915封存及仅D评分限制；其余科学和续跑约束不变。由当前C执行者完成此一次有界部分评分，无需另开线程或再问用户。

## 范围与顺序
仅已恢复的c1成功16123条，exact集合绑定gate_c_recovery_c1_20261027_r1/{recovery,successful_pairs}.json；不不断扩展为流式窥看新c2 outcome。先以既定contract_v1/已提交scorer盲提取该集合全部预测，保存完整identity/cell/typed prediction/状态及封存时间/命令，封存前不读gold；可以从raw重新做确定性冻结提取，但不修改规则。已有盲提取若满足同一规则则直接复用核对。原全量seal拒绝部分membership时，只新增明确PARTIAL_INTERIM封存入口/记录，不篡改全量seal或伪造完整性。
封存后允许只为这些identities读取指定scoring prefix三套gold并CPU评分；gold不得传入正在运行的推理worker。只用冻结的LogiQA/BBH typed规则、MATH final-box与MathVerify0.9.0配置/超时。预测parsefail/歧义/截断保持分母，不能用gold改答案/修parser。若发现影响结果的真实scorer工程缺口，报告planning最小证据，不先按gold调规则。

## 报告
LogiQA每cell1572、MATH每cell500必须完整才称完整benchmark准确率；BBH每cell实际N分别展示，标签PARTIAL_INTERIM，仅描述已完成子集，不代表完整6511或27任务macro。展示五组N/正确数/accuracy，BBH各task覆盖，截断/解析失败计数，保留原生重复和标签冲突。不同BBH cell若集合不同，不直接用各自未配对accuracy差推断方法收益；若附delta必须在共同identity交集计算并显式列交集N，仍为描述性选择子集。未覆盖任务不赋0、不缩任务集冒充完整macro。
本次仅acc与描述性诊断，不提前进行12项最终Holm或阶段显著性/迁移结论，不因中途成绩修改候选/窗口/λ/K/prompt/预算/后续执行。报告声明“用户请求的中途解封”，不能再声称全阶段完成前从未看过outcome；方法/规则在新benchmark预测前冻结的历史事实仍保持。
新证据在.planning/phase12/gate_c_partial_score_<attempt>/；人类报告在外层资产/报告/phase12/gate_c_partial_score_<attempt>/，不覆盖历史和raw。允许最小Phase12部分封存/评分CLI适配及合成针对性检查，不动核心推理或广泛重构。
C2继续同16A100/quota/packing2补26792missing，无论此次正零负结果都完成全矩阵；唯一monitor不重复创建。此为非终态交付，C最终仍需跨attempt完整42915封存，D独立全统计/阶段结论权保留。
