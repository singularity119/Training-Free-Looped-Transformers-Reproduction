# Gate B 合同：训练运行时、预检与有限开发

2026-11-06最新顺序见[补充5](loopscope_phase14_gate_b_full_sp_supplement_5.md)：当前FULL FROB后做新配置FULL SP两档，再B验收及独立C执行已授权FULL CE全train1epoch。不等待其他四对，不由B跨Gate。

2026-11-06最新增补：已授权[当前FULL FROB两档比较](loopscope_phase14_gate_b_full_frob_supplement_4.md)，覆盖旧禁止补FULL FROB的条款仅在此新比较范围；旧b18不恢复，不扩其他五对。正式全train124619/1epoch/FULL优先已由用户明确，仍需B验收后独立C执行。

2026-11-05最新平台口径（已直接核对executor用户原话）：用户消息01a1aa7c-3fec-7863-b9a0-1937368fdfa8“重cpu使用灵境”，紧接01a1aa7c-739f-7e40-b253-623d73171b0e“星云只提交训练任务”。因此星云仅提交训练任务（含本次真实forward/backward/optimizer的分布式训练预检和LR短训练），星云全部非终态GPU申请合计≤16；重CPU辅助数据处理在灵境，沿用CPU32/128GiB边界。纯数据处理或独立非训练任务不提交星云。Phase13灵境GPU不计入星云额度、不构成等待依赖。此条覆盖此前“Phase14全部云任务/重CPU也使用星云”的过宽解释。已完成数据/统计成品直接复用，训练batch32×16×1=512、LR验证范围与C/D边界不变。


2026-11-05最新执行覆盖：见 [分布式补充3](loopscope_phase14_gate_b_distributed_supplement_3.md)。用户已授权每卡32、16卡、global512分布式预检及有限LR验证；本项目全部非终态GPU申请合计≤16。下文原pilot数值为历史配方，旧“仅讨论/暂定256/未派发”不再限制本次明确增补；C/D仍未授权。


2026-11-05。本文细化 [科学合同v1](loopscope_phase14_contract_v1.md) 第4–5节，供当前Gate B执行；权限与exact executor由 [control](loopscope_phase14_control.md) 和 [handoff](loopscope_phase14_gate_b_handoff.md) 绑定。A成品只读，C/D不因此获权。用户最新指定正式16卡、总bs初步256，当前优先执行 [容量补充2](loopscope_phase14_gate_b_capacity_supplement_2.md)，测三范围真实单卡batch/OOM上限和吞吐；补充1的容量固定32及严格对齐前置已被覆盖，不据此启动16卡或新增科学pilot。

## 1. 下发前全局审计处理

已在创建B executor前读取 [全局研究统筹与论文主线讨论线程](codex://threads/01a1771a-25bc-7223-839a-a13dbf586cc3) 的审计turn `01a1a6b5-eb58-7351-b1d9-273d229ae3a1`（用户审计请求 `01a1a6b5-ecb9-77d1-9a09-85f5984cbd96`）。这是只读设计审计，不是已观察到的训练失败或独立改变科学范围的授权。

| 审计事项 | B的处理 | 不作的科学推断或更改 |
|---|---|---|
| KV/位置/checkpoint歧义 | 明确训练无past、推理分轮KV、相同真实token位置及重计算无副作用，检查全部有效位置logits | 不复用Phase13 first-cache分数，不宣称仅有use_cache=False就足够 |
| FULL内部缩放可能降低绝对正则 | 固定校准集采集H/R与代表参数尺度诊断 | 不把风险称为已发生；不偷偷换成相对残差损失 |
| beta全局比例掩盖局部作用 | 固定全trainable原始梯度域；补窗口内外比例 | 不自动按局部比例重新标定，不称Adam更新等强 |
| 开放训练终答与字母评测不同 | 灵境CPU做格式聚合，dev按构造字段分段报告 | 不改A数据、补造选择题或用GPQA调参 |
| 1M与32M scheduler歧义 | pilot独立1M短日程，正式预算重新起日程 | 不把短pilot最佳值称为正式最优 |
| Holm与阶段研究价值 | 保留预算止损解释及C前冻结要求 | 不将未显著等同于无价值，不加Native微调或扩组 |

B可以在这些实现澄清和解释限制下推进；没有材料性理由重开已PASS的A。格式统计作为B的只读补充，写新sidecar，不修改A封存成品。

## 2. 固定输入与B训练配方

- 数据：复用A接受的 `a5_jinja_20261104T165600Z`，MegaScience revision `8df5586005374acba25aecc4f5469ce30fec605c`；8,192视图126,119条、train124,619/dev1,500，split1400、order1401及现有ID清单不变。
- 模型：用户最新明确“就用13阶段推理用的ckpt做训练”，指定 `oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/`。绑定 `MODEL_SOURCE=USER_DESIGNATED_PHASE13_OSS`、`MODEL_REVISION=UNVERIFIED_OSS_COPY`；不再下载或证明HF权重revision，不把该副本冒称cdbee。原checkpoint只读，每个pilot从同一初始副本出发，后续若C/D获权也须保持共同初始模型。
- A数据tokenizer继续为 `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`，与权重来源标签分开记录。先用云端脚本核实际模型结构/词表大小和token映射/special-token兼容性，只输出聚合；不静默更换tokenizer、重标记化A数据或改成员，实际不兼容才报告planning。记录模型分片/配置/加载等可读证据，不生成内容摘要值。
- B启用v1训练配方：0-based inclusive窗口15–18、block K=2、Euler步长1/2，两轮共享同一权重、不detach；BF16、无量化。三范围及三损失不变，窗口LoRA rank8/alpha16/dropout0，目标投影按v1。
- AdamW betas=(0.9,0.999)、eps=1e-8、weight_decay=0、clip_grad_norm=1；本B原18pilot有效batch32完整样本不变。当前容量probe为accum=1、实际工程batch=mb，不受32上限约束；正式16卡/总bs初步256另待冻结。跨样本attention packing禁用；计数与loss按实际监督token/样本数归一，不drop、不重复补齐科学训练成员。
- 训练随机seed1401，各pilot相同；model随机性和数据顺序分别记录。校准128题取A现有train校准清单，pilot按既有train共同顺序取达到1M监督tokens的最短完整样本前缀，允许仅末样本overshoot；新清单及计数只留云端，agent读聚合。
- 这些是B开发配方；C约32M正式预算、资源/时长及是否采用本配方仍须B验收后明确冻结与授权。

## 3. 训练、推理与缓存接口

1. Teacher forcing为整序列因果展开，显式 `use_cache=False` 且 `past_key_values=None`，训练路径不读取或更新KV。梯度跨两轮与后续冻结层传播，不能在窗口之后用no_grad截断。
2. 推理每请求新建cache，按 `(iteration, original_layer)` 分离窗口槽位；窗口外保留原生语义。不得为共享层复制出第二份可训练权重，也不得全局改同一层layer_idx产生串扰。具体cache adapter由实现选择并验证。
3. 同一真实token在两轮使用相同RoPE/position/cache_position；第二轮不使序列位置或已缓存长度翻倍。padding位置按实际attention mask映射，不由tensor长度猜有效位置。
4. 训练若启用activation checkpoint，显式 `use_reentrant=False`。重算函数不得追加KV、改变全局轮次状态、往外部列表重复追加正则；loss张量走可微返回/聚合路径。冻结前缀输入不需梯度的情况下仍须验证窗口可训练参数梯度。
5. 同一合成短序列比较Native/K1；K2整段、分块prefill、逐token路径比较全部非padding位置的全词表logits，并覆盖实际padding批次。预先记录dtype容差，不能看结果后逐次放宽。checkpoint开关对同输入loss/梯度对齐；正式采用分片时再核受影响的梯度/保存路径，不做额外框架矩阵。

规划核读的 [Transformers v4.57.1 Qwen3实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py#L190) 在收到非空past时执行cache update；[PyTorch v2.10.0 checkpoint实现说明](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/utils/checkpoint.py#L374) 区分了reentrant输入梯度限制。executor仍须按实际容器版本核对调用接口，不用文档版本强制升级vendor栈。

## 4. 损失与诊断

v1的 `R=G(H)-H`（未乘1/K）、每题最多64个有效prompt位置、固定共同s_ref、FP32 SVD、SP/FROB公式均保持。CE按全局有效监督token数归一，正则按全局样本×K归一；累积或DDP不可平均不同分母的局部均值而改变目标。

beta标定域固定为本范围全部、按参数对象去重后的trainable参数。CE/正则梯度先完成相同全局校准归约，取拼接L2范数，在clipping和Adam之前计算；某损失对参数无梯度时贡献0，不从另一项的域删掉该参数。仍用 `r={0.01,0.10}`，不以局部诊断更改公式。零或非有限范数先定位梯度路径，禁止用隐藏epsilon制造可用系数。

只在固定128校准子集和同一prompt位置，至少于初始及每个pilot末尾输出如下聚合：

- 每轮 `||H||F²/m`、`||R||F²/m`、`||R||F/||H||F`、top-1残差能量占比；零分母记未定义，不隐藏替代值。
- embedding、attention o_proj、MLP down_proj、final norm及窗口内/外代表参数组的范数和相对初始变化；初始范数为0的LoRA项单列绝对变化。
- 标定时全trainable域及窗口内外的CE/正则梯度范数与比例；正常训练记录实际更新/梯度聚合，不追加Adam等强匹配实验。

上述仅用于区分整体尺度变化、窗口趋向恒等映射和谱形状变化，不进入loss、pilot排名或额外停止阈值。正则降低不证明循环精炼、稳定性或推理机制改善。

## 5. 监督格式及dev统计

B的辅助灵境CPU任务只读A已接受候选/原始引用，按完整候选、train、dev分别汇总：reference_answer多行率、原answer已有终答标记率/数量、渲染后末行类别（严格A–D终答/其他文本/缺标记）、追加终答占监督token比例。统计来自脚本，禁止agent查看正文、原始token、逐题异常或语义判定。

dev主选择指标仍是全部assistant监督token的加权CE。额外报告原answer段、追加 `Final answer: {reference_answer}` 段及EOS的分项token数/CE；字段边界依渲染构造，不搜索第一个终答标记来猜分段。原answer可能已有终答，因此不将其笼统称为纯解释CE。诊断sidecar不改训练mask、模板或A成员；无法可靠映射的边界显式汇总，不静默重分词改变训练样本。

不使用GPQA输入、gold、预测或历史准确率进行B调参/格式评估；缓存/生成接口用合成输入和允许的train数据做工程验证。C/D前再冻结评测parser及继续标准。若以后正收益伴随提取率变化，只能支持完整方案在约定协议下改善，不能全部归因推理能力。

## 6. 有限开发与scheduler

用户最新关闭一项旧pilot恢复：FULL FROB beta2所在b18被平台低GPU利用率政策自动终止，用户明确不用重提。以下18项为原设计，现B交付接受17项完整结果及该项中断/终止证据，不要求补跑、不申请例外；FULL FROB两档选择保留为未完成，不用中途loss或单个完成候选冒充完成比较。当前优先三范围容量扫描；新batch学习率讨论完再下发。直接授权与消息定位见control，终止证据见`gate_b/full_pilot_platform_termination.md`。

先完成工程和资源预检，再执行既定18个pilots：三范围各两档CE LR（共6）；每范围SP/FROB各两档beta（共12）。LoRA LR={5e-5,1e-4}，WINDOW/FULL LR={5e-6,1e-5}。本范围三损失共用所选CE LR；s_ref和beta按v1的固定校准规则。

每个pilot用同一1M最短完整样本前缀和seed1401。先按全部dev token-weighted CE最低选LR/系数，平局分别选较小LR/beta；分项CE和尺度诊断不改排名。18M是名义监督token总额，实际包含每次末样本overshoot，另报告prompt计算、校准/dev及工程失败开销，不把它等同于GPUh。

**消除schedule歧义：pilot采用独立短日程，不是正式32M日程的前1M。** 对实际prefix样本数N，以有效batch32得到optimizer update总数T=ceil(N/32)，不按microstep或卡数计。warmup W=max(1,ceil(0.03T))；在配置中保存每个optimizer update的学习率序列：W步从0线性到候选peak，随后余下步cosine降到0；W=1/T过短等工程smoke边界显式处理，18个pilot共享同一规则。最后更新使用冻结序列最后一项，不依scheduler.step调用顺序产生隐含偏移。

正式C若获权，重新初始化模型、optimizer和scheduler；horizon按正式成员/最终有效batch重建。现有选择只受batch32短日程支持，不证明暂定batch256适用或最优，不自动LR乘8。单卡补充只验工程容量/吞吐；用户最新要求新batch学习率先讨论、讨论完再下发，目前属于讨论中未派发范围。历史batch256/lr5e-6可供规划参考，不改变现行运行配置；单卡结果以非终态`GATE_B_MICROBATCH_RESULT`回planning后再明确候选/预算/日程。短日程选出的参数不保证长日程最优，保留此有限预算限制，不据此追加搜索或挑赢家延长。

## 7. 最短执行顺序与B出口

1. 固定模型/容器来源；CPU格式聚合与最小模块实现可并行。
2. 合成短序列GPU前后向/更新/保存重载：覆盖三范围三损失，优先一次最小真实任务确认入口，再扩展必要组合。
3. 测实际上尾长度、SP的64行路径、有效batch32的累积形态及保存重载；实际选择的分片/多卡拓扑另有代表性证据。小样本或underfilled batch不能外推正式峰值。
4. 产出三范围/三损失吞吐与显存、18pilots及C九组预计GPUh，随后按已获B资源内运行pilots；不等待无关文档或重复全套测试。若需要更改有限候选、预算、loss或资源上限，先报planning而不自行改变。
5. 交付实际运行包、配置、参数与optimizer清单、数值/梯度/cache及重载聚合、格式/尺度诊断、18pilot成员/预算/选择结果、s_ref/LR/beta和C成本建议。工程路径或pilot无效须修复，不能作为科学阴性；B不以超过Native为PASS条件。

B验收核对：关键计算/梯度/重载证据，已完成旧pilot的同源同预算及选参规则、用户关闭项的中断证据与缺口披露，资源/成本与成品可加载；不因FULL FROB beta2未补齐反复退回执行方。资源项含用户新增容量补充，不冒称16卡已验证；旧pilot须标17完整+1中断，FULL FROB两档选择未完成。满足当前范围后停止加固，正式配方未决项另行明确；C/D继续保持独立授权。当前研究是完整训练后Loop候选筛选，未包含Native微调对照，不作Loop或谱机制独立因果归因；448题、单seed、Holm未显著只表示本阶段预算协议未达继续标准。
