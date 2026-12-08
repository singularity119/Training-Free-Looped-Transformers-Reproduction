# Phase 13：谱间距与联合头部局部滤波

状态：首轮开发计划 v0，2026-11-02。本文件定义规划；具体执行权以 control/handoff 为准。

## 问题与来源

区分固定比例衰减过强、近重根方向不稳定、主导方向有害假设不成立。Phase12 Gate D 报告显示 C2 相对 LoopK2 在 LogiQA -1.1450pp、MATH +0.2pp、BBH macro +0.4284pp，均无校正显著增益；不据此宣称泛化。源：外层资产/报告/phase12/gate_d_full_20261027T0902Z/REPORT.md。

ReSN https://arxiv.org/html/2404.12008v6 §3–5 是推荐系统训练损失加谱范数平方正则，不能保证 LLM 收益，也不是防换序推理算子。谱近端映射是标准数学；单重 top1 下谱范数平方梯度一步等价 rank1 比例缩减，不包装为原创。Phase9 已有 matched-norm/lag1。

## 冻结范围与六组

Qwen3-4B-Instruct-2507；K2；沿用 C2 窗口15–18的实际索引语义、cache first、block/full、原 Euler 步长、current_t、全程作用范围。A 核对具体配置后冻结，不猜索引。未中心化、未行归一化、FP32 reduced SVD；只改最后有效 prompt token / 当前 decode token。prefill 每 t 拟合，decode 冻结复用同 t 方向及系数。

| 组 | 定义 |
|---|---|
| Native | 无 loop 参考 |
| LoopK2 | 无谱干预 |
| C2 | 原 current_t，lambda=0.5 |
| A | gap-limited，lambda0=0.5 |
| B | 联合头部局部谱滤波，gamma=1 |
| B-MN | 在本组当前残差上计算 B 的反事实更新范数，再均匀缩放本组目标残差；逐 callback 匹配，不声称跨生成轨迹与 B 实际范数相同 |

同任务所有组模型/tokenizer、题集、prompt、greedy、预算与评分相同；默认 fresh 六组。旧组仅在逐项语义可核验一致时由规划批准复用。不得扩 K3、模型、窗口、prompt、全 token 干预或在线 decode SVD。

## 算子合同

对当前有效 prompt 残差矩阵 R，奇异值降序 s_i，右方向 v_i：

```text
A: l_eff = min(0.5, max(0, 1-s2/s1))
   d_new = d - l_eff*v1*(v1^T*d)
B: tau solves gamma*tau = sum_i max(s_i-tau,0), gamma=1
   d_new = d - sum_{s_i>tau}(1-tau/s_i)*v_i*(v_i^T*d)
B-MN: d_new = d * ||B(d)||/||d||
```

零矩阵/零目标残差保持零；rank1 的 s2=0；A 近重根按公式连续趋零，不设置额外调参阈值；非有限输入报错。B 使用全部非零谱求阈值，不能任意截 top-r；相等阈值方向系数为零，零奇异值不除法。gamma=0 的测试分支为恒等。阈值求解使用稳定累计和，误差容限随 FP32 精度与尺度，A 给出具体数值测试准则。谱(10,9,1)、gamma1 应 tau=19/3、active rank2、尾1保持。

整矩阵理论参照为 min_Z 0.5||Z-R||F²+gamma/2||Z||2²。实际仅改目标行，不能声称整个矩阵近端最优或保证实际谱不换序。B gamma1 只有 active rank1 时等价 lambda0.5。SVD 不搬用推荐论文列和近似。

## 开发面板与统计（A 闭合源身份后冻结）

预算提案：GPQA 128（沿既有 Instruct GPQA 版本，不混 main/diamond）、LogiQA2 test256、BBH256。BBH 预先指定 logical_deduction_five_objects、tracking_shuffled_objects_five_objects、boolean_expressions、date_understanding，各64；按任务类型覆盖选择，不按历史收益。总640题、3840次生成。源顺序上 numpy PCG64 seed20261102 无放回选择并按原始行排序，原生重复不删；若既有 GPQA 源不足128，先回报，不替换源。

开发集已见历史结果，不称未见确认集。8192 max_new_tokens 提案沿 Phase12 已核验路径；A 核对 GPQA 相同预算可用性后冻结。上限31,457,280生成token，另计prompt/SVD；不是 GPU-hours 估计。完整身份列表在任何新结果产生前冻结。

每基准预声明 A-Loop、A-C2、B-Loop、B-C2、B-BMN 共15个检验一个 Holm family，双侧alpha.05；paired bootstrap10000 seed20261102给pointwise95%CI；GPQA/LogiQA exact McNemar，BBH四任务等权macro、任务内配对置换100000 seed20261103，加一修正。Loop-Native及所有组绝对值作描述性，完整报告正零负，不合并为总体准确率。此小样本开发实验不能证明小收益不存在。

沿任务已核验提取器先封存再关联gold；历史 Phase12 v2 有 script/semantic 混用局限，A 必须定位可统一用于六组的确定性入口并提交规划决定，不复用个别样本语义裁决。不因新成绩改parser。解析失败保留分母，基础设施无效单列缺失，禁止当错误零分混入。

## 诊断与停止规则

记录 s1/s2、gap、s1²/sum(s²)、B rank/tau、投影能量、更新量、前后范数、tokens、截断/解析失败、W→R/R→W、耗时成本。历史字段是否真实完整须有工件计数。最小详细诊断48题：上述6个数据strata各取选中顺序前8，测 prefill t0/t1 实际改行前后谱、方向绝对cos、头部子空间主角；退化边界记录不适定，不把符号翻转当不稳定。decode只记录有界标量汇总，不持久化所有向量。

谱改善不能替代准确率，相关不等于因果。B 未超过 Loop/BMN 或只有谱变均衡时，不宣称方向特异性；开发支持才提出冻结一个候选的新数据验证，需另定范围。首轮完结即审计，不无限扩任务/网格。

## Gate 与资源

| Gate / 标题主题 | 工作 | 准入 / 出口 |
|---|---|---|
| A / Contract-and-Provenance | 核对源/旧代码/算子和最小CPU数学验证 | 当前授权；证据与冻结建议闭合 |
| B / Local-Filter-Implementation | phase13增量算子、bank、runner与针对性CPU测试 | A PASS；正常路径工程通过 |
| C / Preflight-and-Development | 最小端到端预检，六组开发推理与诊断 | B PASS+资源明确；覆盖与输出闭合 |
| D / Scoring-and-Conclusion | 封存提取、统一评分、统计报告 | C PASS；规划阶段综合审计 |

所有标题 第13阶段-Gate <字母>-LoopScope-<上述主题>，执行 Astra/low，逐 Gate 独立线程。当前只创建A。

资源授权已于2026-11-02更新，唯一当前规则见control“用户资源授权”：灵境A100/H20，可省略quota_project使用小卡池单卡，或按余量使用a100_agi_large/h20_agi_large相关保障组的多卡规格。允许多卡申请而实际单卡预检；不沿用历史16卡。预检不足30分钟，正式并发由实测峰值与吞吐确定，采用安全有界packing。A根据旧运行时证据估范围，C以预检测量更新预计GPU-hours。HPC禁止访问保持；镜像与实际单卡显存按当前规格核实，不把H20默认写成80GB。

执行负责实现/验证/实验；规划每Gate仅检查1–3个关键证据，阶段末一次综合审计。测试闭合即实验，不建通用防御框架、不生成内容摘要绑定、不重审旧Gate。
