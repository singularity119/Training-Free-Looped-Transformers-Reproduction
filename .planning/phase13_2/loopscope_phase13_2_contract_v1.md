# 第13-2阶段科学合同 v1

本版在新模型轨迹/outcome前制定。下述已冻结；标明待A提供证据的实现绑定须在B/C执行前由规划补齐，不能由执行器静默猜测。

## 模型与数据

2026-11-17资源修订：用户授权第二窗[13,17)使用16H20/h20_agi_large_16立即独立提交，与第一窗[15,19)的16A100并行。科学参数和native linear+SDPA不变，各窗完成独立落盘；硬件不同须披露，跨窗差异不作为仅由窗口位置导致的因果证据。此条覆盖旧顺序资源绑定，不改D结论。

2026-11-17用户正式窗口/后端覆盖：用户明确将干预窗口指定为0-based [15,19)先、[13,17)后，各自四bench18组；正式backend=native linear+SDPA。两个窗口独立落盘，每窗完成即保存并评分交付，不能等第二窗。D科学ABSTAIN保持，当前为用户指定窗口实验。每窗正式2143×18=38574；精确18组、schedule、评分及资源以gate_e_handoff冻结。该授权覆盖此前等待双ABSTAIN分支/仅小矩阵建议，不修改历史selector规则或结论。

2026-11-17四组扩展覆盖：按用户在B线程明确授权，比较native-linear/eager、fused-linear/eager、native-linear/sdpa、fused-linear/sdpa。先完成现有eager两组，再新增SDPA两组；每组使用相同366成员及顺序，共1464(group,identity)，各采P0/Panswer。唯一实验变量扩展为full attention backend；其他冻结模型、prompt、BF16、生成参数、anchor及selector全部不变。四组独立，不混合或填补彼此缺失；D对四组分别选窗、绘制原定每组五图，并比较共同样本轨迹、coverage、排名、窗口/ABSTAIN。不得用正式outcome择优。B仅验证eager；SDPA实际兼容与dispatch由C提供证据。后续正式矩阵仍另行冻结。

最终C方向覆盖（2026-11-17）：用户明确“两路线选窗都跑一下，看看选窗结果”，并指定“两路各八卡，a100_agi_large_16”。C native/fused各对同366校准identity生成一次，合计732(policy,identity)，各采P0/Panswer。两路线不混合平均/替代缺失、不按准确率择路线；D每路线各五图、相同冻结selector，并比较共同集合/coverage/排名/窗口或ABSTAIN。正式评测采用一路或两路仍在选窗后、正式outcome前明确，不自动翻倍后续矩阵。下文等待统一kernel选择及fused-only条款均为历史。

最新kernel修订（2026-11-17）：用户要求B分别预检vendor_fused与native_torch两版；上一条单独采用fused的选择由本条覆盖。两版同模型/输入/BF16/eager full attention/TF5.3.0/容差，记录真实dispatch与配对结果；后续C的实际kernel绑定待B证据后planning明确。详见gate_b_paired_kernel_amendment，不自行以正式outcome择kernel。

2026-11-17用户运行时绑定：允许并采用所选镜像自带linear attention/conv/recurrent fused kernels；B先核验环境与代码接口兼容，再做真实模型预检。full attention保持eager、BF16/Transformers5.3.0及原Torch/CUDA不变，不放宽已冻结容差；不能把fallback CPU证据当fused GPU验证。后续采集复用B实际通过并记录的kernel环境；详细边界见gate_b_vendor_fused_amendment。

2026-11-16 EOS绑定：生成调用显式 `eos_token_id=[248046]`、`pad_token_id=248044`。tokenizer.json的added_tokens确认248046=`<|im_end|>`、248044=`<|endoftext|>`；tokenizer_config对应声明eos/pad，chat_template的assistant结束使用im_end。源text_config的eos=248044保留原样，运行参数显式覆盖，不静默继承，不增加双EOS或其他字符串stop。校准/正式所有组统一；原始输出保留实际生成token IDs、终止token及stop reason，batch padding不算生成token。B真实预检核验有效generation配置及终止路径，不因某次输出格式/答案改变EOS。这是生成前的模板实现绑定，不宣称官方revision或默认行为复现。证据见gate_a/model/SOURCE_PROFILE.md及外层资产/数据/phase13_2/model_metadata/。

- 模型：oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3.5-4B/；用户指定副本，不声称已验证HF revision。文本输入、BF16、无量化、无MTP；读取实际config/tokenizer/模板。
- 明确 enable_thinking=False，保留旧任务CoT正文；greedy、max_new_tokens=8192，新tokenizer重新渲染，EOS/pad按实际模型。不复用旧input_ids。精确任务正文、答案语法及source revision由A交证据，C前封存。
- 抽样用 NumPy PCG64 seed=20261116；源按稳定ID规范排序后无放回抽样，保存原始ID/顺序和明确抽样代码；不按gold/正确性/曲线筛选。
- MMLU-Pro官方validation70（14域各5），每题同域排除自身后4-shot；正式旧1203题维持5-shot，披露校准/正式提示差异。示例不得含目标题答案/CoT。
- LogiQA2 English MRC：2026-11-16用户先选择校准侧排除6道同题、保留正式256，随后要求dev按比例抽256，覆盖最初dev全量。固定官方revision=955e1d3df6c59d9bfb44d9913da1e1a27ec14e18，dev1569原始行先排除下列6行得到1563行，再固定随机无放回抽256行，P0/Panswer共用。没有已冻结类别分层，按每行相同抽样概率256/1563执行；独立NumPy PCG64(seed=20261116)随机流，按canonical identity排序候选后choice(replace=False)，记录抽取顺序与最终成员。不因其他benchmark抽样改变该流，不按gold/正确性/曲线补题。保留原始行身份（native ID重复不代表同题），不额外去重；重复题面组作为数据局限报告。正式旧256不变，原test全量为1572。不得混用LogiQA1。
  排除的dev identities：logiqa2/dev/8517/row-0187、logiqa2/dev/9433/row-0259、logiqa2/dev/9493/row-0274、logiqa2/dev/10187/row-0615、logiqa2/dev/8242/row-1143、logiqa2/dev/8164/row-1228。冲突依据：gate_a/data/source_membership_diagnosis_v1.json。其余三benchmark校准规模不变；预计总校准366行（70+256+20+20），以身份核验闭合为准。
- GPQA Main448抽20为test-derived calibration；正式仅余428，历史Qwen比较也仅共同428，不与448总分直接相减。
- BBH四任务logical_deduction_five_objects、tracking_shuffled_objects_five_objects、boolean_expressions、date_understanding各抽5；从旧正式每任务64之外、排除CoT同题后抽取。正式256不变；不足或重复关系不能闭合则报告，不擅改正式面板。
- 校准gold不进入轨迹/selector；few-shot示例答案可用于模板，目标gold只在后续评分权限开放后使用。

## 两位置与轨迹

C采集anchor语法冻结为commit179ce15717c9523e47075ad96f6bbb4dc03d3d3a的locate_answer：终止显式Final answer:/Answer:/So the answer is，合法任务字母/True或False，最后匹配后只允许空白；显式值冲突记ambiguous，预算耗尽未EOS一律truncated/missing。原始IDs定位及merged marker限制照实记录。这是无gold位置规则，不是准确率评分，两路线一致，不因覆盖低而改parser。精确prompt和identity绑定gate_a/data/membership_v2_logiqa256/calibration.jsonl。

P0为实际渲染prompt最后attention-valid输入token，包含模型模板，不排除special token。Panswer为模型自身最终承诺答案首内容token的预测位置；用原始token IDs定位，marker/答案合token时取该token前一位置并报告限制。错误答案照样保留；无最终承诺、截断未完成、歧义锚点记missing，不用gold/EOS/P0补位。任务规则由A提供可执行无gold语法和合token测试，采集前冻结；不沿用历史first-match规则。

两位置来自同一Native生成。P0直接捕获；Panswer按原生cache增量token replay，不以一次性no-cache长前缀重算替代。B用真实模型验证对应step/logits及状态路径。原始B0..B32残差经真实final norm与head，全词表softmax，逐题H和KL(p_l||p_final)，终层投影与原生logits闭合，避免double norm。不混入四选项分布。

## 候选与选窗

假定A核验text层数32；若不同必须返回规划。候选固定0-based半开窗[start,start+4)，start=10..18共9个；entry B_start、exit B_(start+4)，包含中央blocks10..21，每窗3linear+1full；不照抄旧36层42候选。

采用共享AGGREGATE_COMMON_TURN_V3_ABSOLUTE_RATE@3.1.0的数学定义（净H下降/KL上升、共同转折、Q>0.5、max-t rate稳定性、联合分数与确定性tie-break），本阶段绑定名P13_2_FULLVOCAB_WIDTH4_MACRO_V1；不同输入、候选及分层聚合须显式标记，不冒称旧cell复现。2000次bootstrap、seed20261116、频率门槛0.80，保留两种合法ABSTAIN。不得继承共享文档旧摘要绑定要求。

每题先计算标量，再聚合。MMLU14域等权、BBH4任务等权，GPQA/LogiQA题目等权；合并四bench各1/4。bootstrap在每个固定stratum内有放回抽identity，保持stratum大小，联合复用H/K及全层/候选draw，采用random.Random(seed).randrange，stratum/identity按canonical顺序。共同集合位置比较复用同一draw。绝不以平均分布KL替代平均逐题KL。

分别发布P0全量、Panswer可定位子集、共同identities的P0/Panswer；分别四bench及等权合并，主共享窗仅来自各位置合并规则。若某位置某stratum为空，不重新加权假装四bench闭合，合并结果标为不可估计并报告；不是算法ABSTAIN。覆盖/组成敏感性与位置效应分开解释，20题校准明确探索性。

五张主图为四bench+合并，每张行=P0/Panswer、列=H/KL；共同集合视图作为同份交付的补充，含覆盖/区间/候选/attention结构/source-data。不读取正式outcome调曲线或规则。

## 循环与评分待冻结边界

混合缓存必须覆盖KV、conv/recurrent、计数与初始化标志；虚拟pass从同一历史state开始，cache-first stash只提交一次。针对性CPU验证后仍须真实GPU验证。保持旧fixed_t0的t=0仅拟合不衰减、后续复用；不把A/B改t0而仍称旧算法。prefill最后行vs全行不在本阶段矩阵。

正式矩阵、K/步长、谱强度、统计比较族及主评分由D前后合同明确，正式生成前全部冻结。A先提出可执行解析方案，GPQA/MMLU严格B与LogiQA/BBH历史语义口径差异须披露，不能按新成绩选择parser。解析失败留分母，基础设施缺失单列。旧预测只做所需轻量汇总，不重跑历史推理。
