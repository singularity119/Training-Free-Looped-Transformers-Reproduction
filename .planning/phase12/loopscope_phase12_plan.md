# LoopScope Phase 12：固定配置跨 benchmark 迁移

2026-10-26；规划线程 01a1774a-a09f-7100-834a-6aa8a756f91d。
科学与 Gate 顺序以本计划为准；执行身份/资源授权唯一 owner 为 loopscope_phase12_control.md；完整任务合同由 Gate A 提供证据后 planning 冻结。

## 问题与不可变矩阵
GPQA 开发得到的固定 C2/F3 是否迁移到语言逻辑、状态追踪、数学推导？“信息充分、多步整合更适用”仅为假设。Phase11 的格式、长度及同题选择限制保留，不等待/修改 D14。

| 数据 | Native | Loop K2 | C2 current_t K2 λ=.5 | Loop K3 | F3 fixed_t0 K3 λ=.9 |
|---|---|---|---|---|---|
| LogiQA 2.0 English test | fresh | fresh | fresh | fresh | fresh |
| MATH-500 test | fresh | fresh | fresh | fresh | fresh |
| BBH 完整套件 | fresh | fresh | fresh | fresh | fresh |

主模型 Qwen/Qwen3-4B-Instruct-2507；沿 D11 OSS /users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/，目前代码标识 UNVERIFIED_OSS_COPY，不能代入历史 HF revision。Gate A 核实小 metadata/模板及可读来源，禁止下载完整权重或复活历史逐字节比对。
已读 phase11_instruct2507.py、phase11_panel.py、phase11_runtime.py 和 wrapper.py：window [15,18] 是 zero-based decoder layer indices 15,16,17,18，boundaries [15,19]，wrapper range(start,end+1)。block damped_euler，alpha1/beta0、h=1/K、cache=first、decode=full；C2/F3 prefill+decode full 衰减，rank1、自身prompt方向，decode复用prefill bank。Gate B 必须直接核对实际调用链，不以名称推断。普通 Loop 无谱衰减，其余同 K 配置一致。
C2 主候选，F3 预声明第二候选；不能 per-task 取最大，不搜参/扩模型/调窗口，不用新测试结果选择提示或长度。同任务五组模型/tokenizer、样本顺序、prompt、greedy、上限相同，batch1起步；全部fresh。

## 数据与合同落地
来源路线：https://github.com/csitfun/LogiQA2.0 的 English MRC test；https://huggingface.co/datasets/HuggingFaceH4/MATH-500 的 test；https://github.com/suzgunmirac/BIG-Bench-Hard 的 bbh 全部原生任务文件。Gate A 核实可读版本、语言、split、原始数量、完整任务名及实际数量，不用预计数字替代回读。
预设协议方向：LogiQA 0-shot CoT，最终 Answer: (A/B/C/D)；MATH 0-shot CoT，最终 boxed 数学答案；BBH 作者原生 CoT 示例（预期3-shot，逐任务确认）及原生答案类型。示例必须与所有评测题隔离，精确题面/规范化题面直接比较，不生成内容摘要；发现冲突先报告，不静默删题换示例。原生数据重复保留并披露，唯一source ID不能重复；材料性异常由planning冻结处理。
生成上限初案三者均8192新增token，依据D11 Instruct已有8192配方；Gate A/B只依据源协议、输入长度和非测试工程证据完善，formal预测前统一冻结，不看测试准确率/截断后改预算。无额外生成stop串，EOS或预算结束，greedy do_sample=false/num_beams1/repetition_penalty1；原生chat模板，不套Thinking2507模板。
Gold与gold-free输入独立文件；下载/结构化允许读取原始标签仅用于正确搬运，不准用gold调prompt/parser，不运行模型。先封存各benchmark全部五组raw及盲提取，再由评分Gate关联gold。提取时去除gold及旧score，可保留task和合法答案域；身份join保持完整。
评分：LogiQA明确最终合法选项，不扫任意CoT字母；MATH选成熟开源答案提取+数学等价库并锁版本/配置/timeout（Gate A提出确切选择，B合成/非测试验证）；BBH逐任务原生答案域，不套四选parser。歧义/无答案/提取失败/timeout保留分母并计错，另列原因；工程缺失应补齐无效/缺失记录，不能剔除难题。截断若已有明确合法答案依冻结规则评分，截断状态另列。不得gold-aware人工修正或事后替换评分器。

## 统计冻结
每benchmark五组报告N、正确数、准确率。BBH主指标为完整原生任务文件等权macro accuracy，附micro和每任务N/正确数/准确率；不把不同benchmark拼题算总分。
预声明四项：C2−Native、C2−LoopK2、F3−Native、F3−LoopK3。三个benchmark共12项为单一Holm family，双侧alpha .05，全部完成后最终校正，不按结果缩family。
配对95% percentile bootstrap 10000次，seed20261026；LogiQA/MATH按题配对重采样；BBH固定完整任务集合、各任务内配对重采样后等权macro。CI标明pointwise非同时CI。LogiQA/MATH双侧exact McNemar；BBH在任务内以题为单位交换配对方法标签，macro delta为统计量，100000次Monte Carlo双侧置换，加一修正，seed20261027。任务级结果描述性，不把挑选子任务作为主结论。
报告完整EOS/截断/歧义/提取失败、token长度分布、wall time、GPU-hours、卡型、峰值显存、实际并发、OOM/失败尝试；token数不是实际计算成本。按完成状态筛选分析只作探索性，不作无偏因果证据。

## Gate 划分与 canonical title
| Gate | 标题 | 准入与出口 |
|---|---|---|
| A | 第12阶段-Gate A-LoopScope-数据与OSS准备 | 当前授权；三个新bench完整数据、示例与gold隔离、版本/数量/重复、OSS可消费包、合同证据和资源可用性报告 |
| B | 第12阶段-Gate B-LoopScope-推理评分预检 | A PASS；隔离实现、合成评分测试、合同完整冻结；仅获资源授权后进行灵境同路径最小smoke，核实预算/内存/拓扑 |
| C | 第12阶段-Gate C-LoopScope-三基准完整推理 | B PASS且明确资源额度；按LogiQA→MATH→BBH调度，可并行；15面板raw/盲提取完整封存，不读accuracy |
| D | 第12阶段-Gate D-LoopScope-评分统计交付 | C完整封存；关联gold、全统计及报告；planning一次阶段终审后终结 |

每Gate一个独立executor，默认gpt-6.1-sol/high；只绑定当前Gate。每次PASS即推进可准入下Gate；资源未定不妨碍A和B离线部分。不得用先完成bench是否提点决定后续是否运行。
planning每Gate只核1–3项决定性证据；executor最低充分工程验证；阶段末综合审计一次。不能因非材料性文档/格式问题串行返工。

## 资源初案（尚非提交授权）
优先灵境单节点8卡，建议A100-8x-640G及有独立可用额度的a100_agi_large_32（沿D11运行环境）以避开D14 H20占用；备选H20-8x-640G仅在用户明确独立quota后考虑。历史规格/额度不代表今天可用。当前本机ossutil/quakecmd存在；CLI帮助可读取（Java help退出255，不是任务失败）。A先只读核账号可见资源、镜像、独立quota，不读取或打印凭据。
正式前用户明确卡型、总卡数、quota及并发上限；不自动继承D14 16卡，不停止/抢占/管理其job。不连接HPC、SSH/VPN或探测连通性。灵境使用同路径<30min非测试smoke；HPC debug partition条款不虚构为灵境分区。初始独立单卡worker/batch1，无TP/vLLM路径迁移；有界多worker packing需同路径峰值内存/吞吐证据，不改变科学batch或数值配置。
预算按5×(N_LogiQA+500+N_BBH)生成数和每task冻结上限计算，实测smoke给出GPU-hours估计后冻结时间/成本包络；未知吞吐不编造。低风险失败允许保留旧attempt后fresh重试仅缺失/无效项，成功预测不因结果差重复跑。

## 终态与声明
报告到 ../资产/报告/phase12/；阶段终态须三bench全部运行、完整正零负结果、12项比较与限制、回答迁移/超出重复计算/任务类型及格式截断/论文与探索边界四问。不能宣称新benchmark上前瞻性选出C2/F3，只能称GPQA开发后冻结配置的跨benchmark迁移检验；有限benchmark结论不等于普遍推理增强。

## 用户新增Gate E（2026-10-27）
独立并行分支：第12阶段-Gate E-LoopScope-中途准确率分析。用户在C中明确要求acc并交Gate E；以c1已恢复16123条为固定范围，先部分封存后gold。C继续全量补齐，D最终统计不变；不等待C结束派E，E结果不得改变已冻结实验。动态身份以control为准。
