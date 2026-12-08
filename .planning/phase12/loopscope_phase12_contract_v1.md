# Phase 12 冻结实验合同 v1

2026-10-26；Gate A executor `01a1774f-378d-71b2-94bf-2e20e43cd776`。planning于2026-10-26 Gate A PASS后接受下列科学协议；没有正式预测或评分。Gate B须闭合实现和tokenizer工程验证，不能据测试outcome改协议。

## 固定数据与计数

| 集合 | 官方固定来源 | 实际完整规模 | 协议 |
|---|---|---:|---|
| LogiQA2.0 English MRC test | csitfun/LogiQA2.0 `955e1d3df6c59d9bfb44d9913da1e1a27ec14e18`，`logiqa/DATA/LOGIQA/test.txt` |1572|0-shot CoT|
| MATH-500 test | HuggingFaceH4/MATH-500 `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`，`test.jsonl` |500|0-shot CoT|
| BBH native files | suzgunmirac/BIG-Bench-Hard `9ee07bd481feebf959a6b59d61ea57bdcf30964d`，`bbh/*.json` |6511，27文件|每文件作者原生3-shot CoT|

总计8583题，五组共42915次生成。BBH的27个文件（含难度变体）等权 macro 为主，附micro、各任务N/正确数；不能把三个benchmark混为总准确率。

精确官方来源：[LogiQA](https://github.com/csitfun/LogiQA2.0/tree/955e1d3df6c59d9bfb44d9913da1e1a27ec14e18)、[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)、[BBH](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d)。实际数量来自全部原始文件回读。LogiQA作者标记CC BY-NC-SA4.0，BBH仓库MIT；MATH-500 card本身没有明确license字段，不推断额外许可。

全部BBH任务与答案类型逐项在发布的 `inference/metadata.json` 以及 Gate A中文报告。所有原生重复保留：LogiQA14组/14额外行，BBH4组/4额外行，MATH零；精确与NFKC+空白规范化分组相同。BBH causal_judgement两组相同题面（examples32/119、36/104）原生target相反，另行披露但不纠正标签或分母。BBH81个demo题面与全部测试题面在上述两种直接比较中均零重叠；不将其扩写为语义去重或预训练污染证明。

LogiQA原生id有4组重复且题面不同，按已批准identity supplement 2，统一保留原生id并加入原始行序；不删题、不重排。详情和源行在 `package/preparation_report.json`。BBH无原生id，使用task+原始行序。

## 精确 prompt 与生成

LogiQA user message：

```text
Reason step by step, then end your response with exactly one line in the form Answer: (X), where X is A, B, C, or D.

{native_text}

{native_question}

(A) {option_0}
(B) {option_1}
(C) {option_2}
(D) {option_3}
```

MATH user message：

```text
Solve the following problem step by step. End your response with the final mathematical answer enclosed in \boxed{...}.

{native_problem}
```

BBH user message：原 `cot-prompts/{task}.txt` 删除 canary header 与 `-----` 分隔线后的**完整原生 instructional body**（3个原生问题/解答全部保留），随后附 `\n\nQ: {native_input}\nA: Let's think step by step.`。示例与评测题不互换。各变体沿其自己原生 prompt 文件，即使某些示例跨变体相同。

三者均使用单条user role和指定OSS tokenizer原生chat模板，`add_generation_prompt=True`；不添加system提示或Thinking模板。五组Native/LoopK2/C2/LoopK3/F3在每题使用完全相同tokenizer、prompt、顺序、dtype、greedy和预算。

沿D11建议冻结 max_new_tokens8192、do_sample=false、num_beams1、repetition_penalty1、use_cache=true、batch1；EOS为同模型原生 `[151645,151643]`，没有其他stop串，EOS或预算结束。8192依据现有Instruct2507工程配方，而非新测试准确率或截断结果。最大user字符长度分别3167/1854/7742（BBH最大UTF8字节7761）；token长度尚未测，Gate B必须在实际OSS tokenizer上完成完整不截断渲染及输入+8192≤262144检查。总新增token预算上界351559680；GPU-hours未知，不能用token数冒充成本。后续smoke采用非测试合成材料，不按测试outcome改预算。

## 提取、原生答案类型与源题面缺陷

盲提取只能看到raw completion、task、合法答案域及题面选项，不能读gold或旧score。实现须保留typed answer和失败原因。Gate A的 `phase12_data.py` helper只用于合成合同检查，Gate B负责实际推理/评分接入与最终状态一致性。

LogiQA仅接受明确最终 `Answer: (X)`（A–D）；不得从CoT任意字母猜测。提案helper还展示显式 `Final answer:` 与BBH原生 `So the answer is` 结尾子句的识别，后者可与推理同一行。正式LogiQA调用必须限制在自己的格式，不能自动继承所有BBH标记。多个明确final互相矛盾记歧义，裸推理无明确final记无答案。

BBH按作者示例的原生 `So the answer is {payload}.` 结尾子句，另可统一接受独立 `Answer:`/`Final answer:` 行；不扫任意字母、数字或推理中的未标记短语。选项型任务允许字母/原生选项文本；非选项型分别为True/False、Yes/No（sports保持小写yes/no）、valid/invalid、带符号整数、非负计数、右括号序列、排序词序列。括号删除空白后保持符号和次序，再以单空格输出；词序列仅折叠空白、保持词和次序；整数规范为十进制整数；literal保持原生大小写。允许去一个最终句点，不做语义补全、排序词列表或等价答案猜测。

选项文字规范化统一执行 `html.unescape → Unicode NFKC → whitespace collapse → casefold → 去一个末尾句点并trim`，对题面全部选项、明确最终文字、评分阶段原生text target完全一致。按planning supplement3：明确合法括号字母直接映射唯一option identity；有附带文字时必须与该字母题面文字一致，不能字母/文字各取有利者。纯文字唯一匹配题面选项映射option，匹配多个记歧义，零匹配保留typed text。评分时原生target用同一转换，option只与同option比较，typed text只与同规范化text比较；不将零匹配文字猜成某个字母。原生target本身多匹配记 `source_target_ambiguous` 并保留分母。

源缺陷必须保留并单列：`ruin_names` examples[99]/[144]选项在原文中被拆碎、target完整名称未出现在单个选项；`snarks` examples[86]A/B原文完全一致但target明确(A)，预测明确(A)仍正常评分。`movie_recommendation` examples[163]原生target为文字。没有修补题面/重建选项/改gold/行号特例；没有因此把整题任何输出一律计错。

MATH精确锁定成熟 `lm-eval v0.4.9.1@d021bf846218f1bb3bdc0603864789329476d464` 的 `last_boxed_only_string`，先取最后完整braced boxed；最后box损坏不救回前box，无box/裸数/fbox均失败。再用 `math-verify==0.9.0` 数学等价；准确依赖、parse/verify选项、6位float rounding、strict变量/集合/元组、5秒内置和15秒外层CPU子进程timeout见 [gate_a_math_scoring.md](gate_a_math_scoring.md)。12/12自造合成case通过；没有测试题参与选规则。中间多个box可能被库合并FiniteSet，故必须先隔离final-box。

歧义/无答案/提取失败/timeout均留原分母计错并列原因；工程缺失需补无效/缺失记录，不能删难题。截断状态独立记录；有完整明确合法final则按同一规则评分。gold解析工程错误显式报错，不能静默删除或事后换scorer。C先封存每benchmark全部五组raw及盲提取，D才关联gold。

## 配方、统计和资源边界

科学矩阵、数值配置与12项Holm family沿plan，不新增候选/窗口/调参；B须直接核对Native和普通Loop无谱衰减以及C2/F3实际调用链。模型保持 `Qwen/Qwen3-4B-Instruct-2507`，OSS小文件回读支持36层/BF16/原生nonthinking模板，但权重来源仍为 `UNVERIFIED_OSS_COPY`，不代入历史HF revision。

统计：每benchmark五组N/正确数/准确率。四项预声明C2−Native、C2−LoopK2、F3−Native、F3−LoopK3；三benchmark共12项单一Holm family双侧alpha.05。paired percentile bootstrap10000、seed20261026；BBH固定27文件集合，任务内按题配对重采样后等权macro。CI为pointwise。LogiQA/MATH exact McNemar；BBH任务内逐题交换标签的100000次双侧macro置换，加一修正，seed20261027。任务级描述性，不挑子任务做主结论。

记录EOS/截断/解析状态、token分布、wall time、GPU-hours、卡型、峰值显存、实际并发、OOM和失败attempt。当前账号quota余量/镜像资格未核实，卡型/卡数/独立quota/并发上限仍需用户明确；A无GPU任务且不因此阻塞。D11 start自动评分、三组固定和worker A100硬编码不能直接套用五组Phase12；B隔离接入，不能修改旧数值core或接管D14。现有资源与调用链详见 [gate_a_resource_facts.md](gate_a_resource_facts.md)。

## Planning冻结补充（优先于上文提案措辞）
上文所有“建议8192/建议冻结”现确定为max_new_tokens=8192；三benchmark同值、五组同题同预算。模型/数据/prompt/评分依赖/统计按本合同与phase12 plan固定；实现缺陷只能按冻结语义修复。生成seed=20261026+全局canonical_index，各cell同题同seed；greedy不赋予抽样重复含义。
正式资源用户已明确：灵境quota_project=h20_agi_large、总16H20。短工程预检用户允许不传--quota_project使用小卡池；Gate B先单H20独立worker，batch1、packing1、<30min，未通过不扩大。正式GPU-hours由smoke实测估计，不能把短输入峰值当8192长形态容量证据。正式16卡拓扑须实际核验，单卡smoke只证明单worker路径。
没有浏览器UI/HPC权限，不接管D14。UNVERIFIED_OSS_COPY如实报告，五组使用同一实际OSS模型副本与tokenizer文件。当前没有formal outcome，科学冻结先于全部预测。
同一题多个明确final标记若typed规范化答案一致可接受；若互相矛盾则ambiguous_final。LogiQA只能使用指定Answer:合法字母格式；BBH可用合同列明的原生标记。不能仅因标点表示不同把同一答案判冲突。MATH固定最后完整box规则及损坏末box失败，不追加gold-aware修正。
