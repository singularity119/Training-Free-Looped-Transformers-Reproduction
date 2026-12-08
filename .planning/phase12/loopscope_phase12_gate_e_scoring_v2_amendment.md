# 用户要求对齐Phase11明确最终选择：评分v2
2026-10-27；用户在planning明确“评分要求放宽到对表11阶段的评分标准”。planning读取docs/gpqa_final_choice_v1_protocol.md确认采用Phase11 D13 final-choice-v1.0，而非此前已发现格式漏提取的whole-output S2。
EXECUTOR=01a17b0a-5c3d-75b0-8d9c-0dfee59ae746
STATE=AUTHORIZED_V2_RESCORING

## 当前E交付与新范围
已交严格v1的16123条结果保留，不覆盖。planning已核先封存后gold时间、逐题完整加总与代表性Answer: D原文，确认严格LogiQA解析因缺括号计错，非模型无最终选择。此次由同Gate E执行用户新增v2评分，不新推理，不改C配置/调度。E暂不关闭，唯一v2终态交付后再验收；此前v1终态作为独立历史交付保留。
固定集合仍c1 16123；LogiQA/MATH完整，BBH部分。最终Phase12也采用这版按任务类型对齐的v2作为用户修订主口径，同时保留v1严格敏感性对照；明确v2在已见中途v1结果后修订，不能宣称评分方案前瞻冻结。原15cell、数据/prompt/8192/候选和12项统计方案不变。

## 规则
实际读取Phase11 D13文档和gpqa_final_choice.py，仅迁移最终承诺语义，不照搬四选项固定域、448分母或Phase11统计family/seed。
LogiQA及BBH选择题：接受合法域内大小写字母、括号/Markdown/boxed/单独答句和明确自然语言最终选择，不要求Answer: (X)或独立Final行。优先明确final/conclusion，清楚撤回后的更正有效；未解决冲突、字母与选项文本矛盾记歧义；排除、条件、猜测和推理内字母不是答案。选项文本须唯一明确映射且无需解题；保留原文跨度和映射证据。源缺陷仍沿typed option/text补充，不修源题、不拼碎选项。不能为提升acc只挑旧错题处理。
BBH非选择题：同样放宽最终承诺的呈现形式/标记要求，但按既定原生答案类型（布尔/yes-no/valid-invalid/整数/括号序列/排序词序列）提取，不硬套字母。保留语义/次序/类型，不把计算中间值当最终答案、不重新解题。复杂/冲突案例逐条无gold审阅。
MATH保持成熟final-box+MathVerify等价规则与依赖/超时。Phase11选择题协议没有数学等价标准，不据此擅自改数学判分；MATH结果原样复用并明确该部分未变。

## 必须先盲提取封存再评分
此前已看v1汇总，须如实披露不能称从未见结果。建立新的匿名随机顺序审阅视图，只含匿名id、完整output、必要无GT题面选项及原生答案类型，剥离gold、原extraction、correct、cell/config、旧score、canonical index。join脚本隔离保存。格式安全规则先合成验证，再对全部适用原文统一运行；复杂语义必须实际逐条完整审阅，可用最多3有界只读审阅子agent，不能带gold或旧结果。不能把REVIEW_PENDING写成已完成或算错掩盖漏审；无法完成应准确报告剩余与原因。
每条保存selected typed answer/null、规则版本、原文证据字符位置、歧义原因/审阅方法；新选择全部封存后再关联gold。禁止看到gold后改逐条选择/规则。实现与报告必须保留v1/v2并列、净格式恢复及分母/失败状态；恢复分数不等于模型能力提升。
BBH仍只已完成子集、逐task覆盖，不冒称完整macro；各组N不同配对delta只用交集。此次不提前最终12项Holm/阶段结论。C续跑完全不受成绩影响。

## 权限与交付
原E CPU/只读OSS权限及保护边界保持；允许新增独立phase12_v2提取/评分侧文件、定向合成测试、fresh报告目录，不改正在运行C worker或原v1 scorer。不训练/推理/HPC/浏览器/调度/monitor。遇普通工程缺陷继续低风险修复，不重新请求已授权范围；涉及数学语义/数据/科学变更才报planning。
交付完整v2及v1对照、证据/封存/gold访问顺序、实现revision、报告路径。终态GATE_E_V2_FINAL_AUDIT回planning并确认；用户可见报告在外层资产/报告/phase12/。此用户修订并非v1工程返工预算，不抹去历史。
