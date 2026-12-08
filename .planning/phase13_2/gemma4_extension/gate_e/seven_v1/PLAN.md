# Phase 13-2 · Gemma Gate E 跨模型迁移评测

E4B-it 与 12B-it 共用 seven.json。Qwen 历史实验用于选取代表配置。每组均运行 GPQA Main 428、MMLU-Pro 1203、LogiQA 2.0 256、BBH 4×64。每模型一个用户确认窗口，六个 Loop 共窗。每模型 15,001 个配对，两模型合计 30,002。

|历史 ID|依据|同 K 对照|
|---|---|---|
|Native|原生基线|—|
|LoopK2|普通 K2|—|
|LoopK3|普通 K3|—|
|sfa_fixed_t0_m1_l1.0|Qwen SFA Mean4 第一|LoopK2|
|sfa_current_t_m1_l0.9|Qwen SFA GPQA 第一|LoopK2|
|K3_current_t_lambda0.5|Qwen 原 18 组 SVD Mean4 第一|LoopK3|
|B|Qwen 原 18 组 SVD GPQA 第一|LoopK2|

SFA 直接使用 phase13/sfa_round1_20261118/code/sfa_runtime.py 的正式实现。基础种子 20261118，由历史 benchmark 名与题目 identity 派生 CPU 高斯单位方向。m=1 执行一次归一化的 XᵀXq 更新。fixed_t0 在预填充 t0 拟合，t0 不衰减，后续 pass 使用 t0 方向；current_t 在预填充各 t 拟合并用于同 t，解码沿用各自方向。K 为窗口循环次数。精确 SVD 使用 Phase11Runtime 的单方向衰减；B 走 Phase13Runtime('B')、joint_head、gamma=1，完整系数与滤波由历史算子计算。B-MN 独立分支不入选。

E4B 已获用户确认 [17,21) 并授权星云提交。12B 以 12b_pending.json 记录待确认状态，需先交付 P0/Panswer 逐层 entropy/KL 曲线和候选窗口分数，由用户确认并授权。历史 E4B 预测按模型、窗口、配置、题目和生成终止校验后复用，保留来源以及旧配对编号。

回读用 validate_readback.py，先核验唯一 15,001 对，再按冻结解析规则生成匿名复核任务。postprocess.py 的 seal、score、report 依次完成封存、关联 gold、汇总。MMLU-Pro/GPQA 用 exact_final_line_v1，LogiQA/BBH 用 semantic_final_choice_v1。主表 main.csv 每配置一行，四项 ACC 各占 1/4，U 保留分母，两列差值均为百分点，普通 Loop 对照列仅在干预组填写。
