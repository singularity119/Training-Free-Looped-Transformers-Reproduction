from pathlib import Path
R=Path(__file__).resolve().parents[4];A=R.parent/'资产';O=A/'报告/评分统计口径'
def write(name,text):
 (O/name).write_text(text.replace('{R}',str(R)).replace('{A}',str(A)),encoding='utf-8')
write('历史阶段评分统计口径索引_v1.md','''# 历史阶段评分统计口径索引 v1

整理日期：2026-11-03。根据用户最新澄清，重点是此前的S2，其他阶段保留导航。本次只整理本地合同、代码和历史报告，没有重新评分、运行模型或读取远程数据；索引不替代历史冻结合同，也不自动授权统一重评。

## 优先阅读

1. [S2历史规则与统计明细 v1]({A}/报告/评分统计口径/S2历史规则与统计明细_v1.md)：精确语法、S0/S1/S2差别、整段与final区域、失败分母、各实验family/seed、历史GPQA对照。
2. [其他阶段及后续口径简表 v1]({A}/报告/评分统计口径/其他阶段及后续口径简表_v1.md)：Phase1–13导航，区分选择器统计和最终ACC，重点列Phase12 v1/v2、作者对照及invalid边界。
3. [当前明确最终选择与统计口径 v1]({A}/报告/phase13/明确最终选择与统计口径_v1.md)：当前宽松终答规则及Phase13已验收修正。它不是S2的另一个名称，也不覆盖历史S2。

## 读历史分数时必须同时写清

`实验/模型与解码 → 题集与N → 提取区域 → parser版本 → 失败处理 → 聚合权重 → 比较family与统计种子`。

只写“S2准确率”不充分：D8/D9的S2读thinking闭合后的final区域，D10/D14读整个生成输出（含thinking）；同一regex也会产生不同预测。GPQA的A–D版本不能原样用于MMLU-Pro。解析失败计错与评分器invalid导致accuracy=null也不能混用。

选择器的H/KL、排名、bootstrap选择频率不是答题ACC。生成seed、选项shuffle seed、bootstrap seed是三个不同参数；不能因为日期相近就互换。

## 已核实的历史关联

D5/D6 CoT下C2=244/448、普通LoopK2=226/448，属于旧whole-output S2；当前Phase13修正为C2=63/128、LoopK2=68/128，属于明确最终选择。当前C2同128输出与历史D11一致。不能把448总体与128子集、旧S2与新规则、不同平台/模型revision状态的差异归结为单一原因。

证据：[已验收GPQA复核]({A}/报告/phase13/gpqa_answer_audit_20261103_targeted/REPORT.md)。

## 覆盖与局限

覆盖Phase1–13已有主要口径及本次关注的S2分支，并非穷尽每个历史snapshot、attempt或临时诊断。标注“未确认”的参数没有从相邻阶段补猜；标注“代码默认”的参数不冒称历史run实际配置。部分早期raw只在旧HPC，当前只核对本地合同/聚合，未开展新的逐题审计。

核查记录：[本次文档证据目录]({R}/.planning/phase13/scoring_protocol_inventory/20261103_s2/)。
''')
write('S2历史规则与统计明细_v1.md','''# S2历史规则与统计明细 v1

日期：2026-11-03。本文记录历史实际口径，供复现和解释；不修改旧parser或旧分数。下文“接受”表示能提取预测，不表示答案正确。

## 1. GPQA S2到底做什么

权威实现：[phase11_s2.py]({R}/src/tflt/loopscope/phase11_s2.py:10)，共用语法来自[phase11_posthoc.py]({R}/src/tflt/loopscope/phase11_posthoc.py:7)。

处理流程：对传入文本splitlines；每行strip外侧空白；用以下正则进行整行fullmatch，忽略大小写；将匹配字母转大写。只要所有匹配行中的**不同字母恰好一种**，就接受该字母。不是“取最后一次”，也不是“最后一行必须是答案”。

```python
S1_PATTERN = r"final[ \\t]+answer[ \\t]*[:：][ \\t]*(?:\\([ \\t]*([A-D])[ \\t]*\\)|([A-D]))[ \\t]*[.!;,．！。]?"
```

允许：Final与answer之间一个或多个水平空白；中英文冒号；裸字母或括号字母；水平空白；可选一个指定尾标点。拒绝Markdown包装、额外答案说明和不匹配的自然语言。具体状态：

|匹配结果|answer_mode|extraction_status|预测|
|---|---|---|---|
|零条合法行|no_match|no_valid_final_line|null|
|一条合法行|single|unique_valid|该字母|
|多条合法行但字母相同|consistent_multiple|unique_valid|相同字母|
|合法行出现不同字母|conflicting_multiple|multiple_valid_final_lines|null|

同一字母重复两次可以接受；先A后明确改B，即使人能看出更正，S2仍会因两个合法字母而拒绝。反过来，一个不匹配语法的撤回句不会被S2理解，因此“唯一合法行”也不保证语义上仍是最终承诺。

## 2. S0、S1、S2的区别

|版本|合法行|重复同字母|不同字母|性质|
|---|---|---|---|---|
|S0|精确`Final answer: (X)`，大小写/格式严格，字母受任务域限制|只要合法行超过一条就失败|失败|原严格规则|
|S1|上面的宽松整行语法，GPQA仅A–D|仍要求恰好一条匹配，重复也失败|失败|见格式诊断后新增的事后规则|
|S2|沿S1语法|不同字母集合只有一个就接受|失败，不取最后答案|允许一致重复的事后修订|
|D13/当前最终选择|语义上的明确最后承诺，可用文字、Markdown等|通常接受|明确解决冲突的更正可以接受；真正冲突未决|独立新版本，不叫S2|

S0证据：[extract_final_answer]({R}/src/tflt/loopscope/phase11_accuracy.py:19)；S1正式合同：[D2 handoff]({R}/.planning/phase11/loopscope_phase11_gate_d2_handoff.md:7)。

## 3. 可直接对照的例子

下列为合成示例，已用现有GPQA S0/S1/S2函数验证，不涉及重评实验。

|传入文本|S0|S1|S2|
|---|---|---|---|
|`Final answer: (B)`|B|B|B|
|`final answer： b.`|失败|B|B|
|两行均为`Final answer: (B)`|失败|失败|B|
|先`Final answer: A`，后`Final answer: B`|失败|失败|失败|
|`**Final answer: B**`|失败|失败|失败|
|`Final answer: B. Blue`|失败|失败|失败|
|`The answer is B`|失败|失败|失败|
|`Final answer: B`后接`No, I choose C instead.`|失败|B|B|
|只有`214 is in the range 200-220`|失败|失败|失败|

最后两例解释为什么S2不等于“理解最终选择”：它不读取撤回语义，也不做答案文本映射。当前口径会重新判断这些情况，但必须先确定预测、后看gold，保留原文和来源。

## 4. 提取区域：同叫S2也不能混为一套分数

|实验|模型/生成概况|交给S2的文本|分母及范围|
|---|---|---|---|
|D2|原Instruct2507，旧2048输出事后重评|原完整generated_text；S1而非S2|18×448；保留S0|
|D3/D4|Instruct2507，8192，D4完整矩阵最终采用S2|whole generated output|D3部分snapshot不可冒称448全量；D4 18×448|
|D5 GPQA、D6|Instruct2507，greedy8192；D6另区分CoT/direct和full/prefill-only|whole output S2|各cell448，不池化重复为2N|
|D7|Instruct2507，MMLU-Pro 5-shot CoT/8192|whole output，S2-MMLU合法域适配|5×12032，14类别|
|D8/D9|原版Qwen3-4B，thinking，采样32768|首个生成thinking闭合后的final区域；未闭合计错|每组448，三组；D9为OSS副本，revision未独立核实|
|D10|Qwen3-4B-Thinking-2507，greedy8192|whole generated output，包含生成thinking|每组448，三组|
|D11|Qwen3-4B-Instruct-2507，greedy8192|whole generated output|每组448，三组|
|D12|原版Qwen3-4B，关闭thinking，greedy32768|整段视为final，whole-final S2|每组448，三组|
|D14|Thinking-2507，greedy32768|whole output S2；final_text只是诊断|每组448，三组；原S2已验收，不冒称已做D13新重评|
|Phase13严格GPQA|Instruct2507，greedy8192|whole output，同GPQA S2|128题×6组；后续宽松重评分另列|

来源：[D4]({R}/.planning/phase11/loopscope_phase11_gate_d4_handoff.md)、[D5]({R}/.planning/phase11/loopscope_phase11_gate_d5_handoff.md)、[D6验收]({R}/.planning/phase11/gate_d6_final_audit.md)、[D7]({R}/.planning/phase11/loopscope_phase11_gate_d7_handoff.md)、[D8]({R}/docs/loopscope_phase11_d8.md)、[D9]({R}/.planning/phase11/loopscope_phase11_gate_d9b_handoff.md)、[D10]({R}/.planning/phase11/loopscope_phase11_gate_d10_handoff.md)、[D11]({R}/.planning/phase11/loopscope_phase11_gate_d11_handoff.md)、[D12]({R}/.planning/phase11/loopscope_phase11_gate_d12_handoff.md)、[D14]({R}/.planning/phase11/loopscope_phase11_gate_d14_handoff.md)。D4 handoff初始S1提案已由最终S2结果替代，复现应读最终版本，不只读初始handoff。

## 5. MMLU-Pro不是GPQA的A–D硬编码版

D7 S2-MMLU保留整行语法及重复一致归并，但识别A–Z并按每题实际选项数限制域。符合答案行语法却超出该题合法范围，记out_of_range并失败；合法行冲突、无匹配也失败。不能把GPQA A–D函数直接用于含E/J的题。标准答案按原revision/identity映射，不按预测修gold。

证据：[D7评分适配]({R}/.planning/phase11/loopscope_phase11_gate_d7_handoff.md:32)、[S2-MMLU实现]({R}/src/tflt/loopscope/phase11_mmlupro_s2.py)。

## 6. GT、失败和分母

GPQA Main的448个作者源题按canonical顺序，以单个Random(20261008)流顺序打乱四选项；gold是Correct Answer打乱后的字母。不是每题重置同一seed，也不是取128子集后重新shuffle。以identity精确join，不靠文件列序猜对齐。本轮曾独立重放448 permutation并核对历史D11选项及当前256 raw input_ids，见[复核报告]({A}/报告/phase13/gpqa_answer_audit_20261103_targeted/REPORT.md)。

完整历史S2：no_match/conflict等提取失败留完整448或12032分母，计错；脚本计分，不用人工/LLM救答案。截断不自动删除或计错：仍按所传区域及同一语法提取；有合法唯一字母可得分，反复冲突则失败。D8/D9未闭合thinking没有合法final区域，单独计错。基础设施缺失不能当作完整已交结果。

**部分snapshot是例外版本**：`analyze_s2_snapshot`明确各cell own-completion使用实际已完成n，配对只用全cell身份交集；own表不直接给跨组delta，缺失输出不标成模型错误。必须标完成选择偏差，不冒充最终全448成绩。见[实现]({R}/src/tflt/loopscope/phase11_s2.py:62)。

## 7. 统计检验不是S2 parser的一部分

S2只给字母/失败；以下family按实验另冻，不能全套统称“S2统计”。CI均须与多重校正分开理解。

|实验统计版本|比较/校正family|配对CI与种子|
|---|---|---|
|Phase11原18臂矩阵；D2及D4相关全矩阵|Online对Native/同K Loop共30；策略12；Loop对Native2，各自Holm；exact双侧McNemar|题级paired bootstrap10000，20261008；snapshot仅共同完成身份|
|D5两轮复现|两轮衰减候选对Native/同K Loop合20主family；Loop−Native合10次family；不能两轮合并2N|GPQA/Phase11 ARC 10000、20261008；MMLU与Base ARC沿20261002；输入seed和运行seed另记|
|D6 CoT/direct及scope|主4项：两个prompt交互+两个full−prefill；辅助10项各自Holm|10000、20261008；交互为paired sign-flip100000，非简单McNemar；二元配对使用exact McNemar|
|D7 MMLU-Pro|候选对Native/同K Loop四项PRIMARY_4；Loop对Native两项BASELINE_2，分别Holm|category内paired bootstrap10000、20261008；保留原micro权重|
|D8–D12、D14三组GPQA|C2/F3各对Native，2项Holm；不是C2对普通Loop的对照|exact McNemar；D8/D9与D11直接证据为10000、20261018；其他分支具体最终seed应以其analysis元数据核对，不从运行seed推断|
|D13新最终选择，首批D9/D11/D12|三实验各C2/F3对Native共6项Holm；D10增补2项单列，另有8项敏感性|paired bootstrap20000、20261022；不是S2原family，旧S2旁列保留|
|Phase13严格及事后重评分|三个benchmark各五比较共15项Holm；GPQA/LogiQA McNemar，BBH宏平均置换|bootstrap10000/20261102；BBH置换100000/20261103；详见当前规则|

证据：[原矩阵统计]({R}/src/tflt/loopscope/phase11_analysis.py:14)、[D6统计]({R}/src/tflt/loopscope/phase11_d6_analysis.py)、[D7统计]({R}/src/tflt/loopscope/phase11_d7_analysis.py)、[D13协议]({A}/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/extraction-protocol-v1.md)。

## 8. 事前/事后及可比性

S1/S2由已见格式问题促成；D2/S2分析是事后探索，不因Holm显著就成为全新确认性结果。D5/D6虽提前冻了新比较，配置仍来自同题历史选择，重复种子不是新题验证。D13再度放宽最终承诺，先封存新预测再gold，但历史结果已见；旧S2与新分数分开保留。

历史D5/D6 CoT：C2=244/448、普通LoopK2=226/448，C2高4.017857pp；D6 direct则170/448对172/448。当前Phase13修正C2=63/128、LoopK2=68/128。当前C2同题raw与D11一致，但D11没有普通Loop；D5/D6本地缺逐题raw，不能重算恰好这128题。因此不能把排名变化全部归因于S2，也不能否认用户记得的历史正差异。

## 9. 后续引用模板

> 本结果使用【实验ID】的【GPQA S2 / S2-MMLU / 最终选择版本】，输入区域为【whole output / 首个thinking闭合后final】；题集【身份版本、N】，失败【计错或其他明确规则】，聚合【micro/macro】；比较family【定义/数量】，CI【方法/次数/seed】，检验【方法/Holm】。属于【预先固定的新实验分析 / 已见数据后的探索】，保留旧版本【路径】。

不要只写“沿用S2”，也不要把这个文档当成允许修改旧结果的授权。

返回：[总索引]({A}/报告/评分统计口径/历史阶段评分统计口径索引_v1.md) · [当前最终选择规则]({A}/报告/phase13/明确最终选择与统计口径_v1.md)。
''')
write('其他阶段及后续口径简表_v1.md','''# 其他阶段及后续口径简表 v1

日期：2026-11-03。用户重点为[S2明细]({A}/报告/评分统计口径/S2历史规则与统计明细_v1.md)，本页只作Phase1–13导航。参数只从本地直接证据登记；未确认不补猜。本次未重评分，也未逐阶段重做验收。

## 1. 两类统计先分开

选择器统计：在无目标gold条件下计算H、KL、轨迹、窗分数、稳定性和ABSTAIN；bootstrap选择频率不是准确率。答题统计：固定输入/候选后，预测与gold精确对齐，计算正确数、ACC和配对差异。二者的总体、聚合权重和seed可能不同。

早期MMLU的teacher-forced choice-loglikelihood是完整候选continuation得分后取argmax，不是从生成CoT解析字母；原选项顺序/GT由固定数据和lm-eval身份对齐，不适用S2。Probe的单token概率又不能冒充完整continuation分数。

## 2. Phase1–7：选择器与最终outcome

|阶段|无标签/选择器口径|答题outcome与统计边界|证据|
|---|---|---|---|
|1|校准probe criterion_v0；有效秩为辅助、不能用于主选窗；代码校准bootstrap为5次、seed20260710|Qwen3-1.7B-Base/MMLU5shot，最终每cell14042/57subjects；lm-eval acc,none。分析代码paired bootstrap默认2000、基础seed20260710并派生window seed；这不是本轮重新核对run metadata。多重family未确认|[runbook]({R}/docs/loopscope_phase1.md)、[分析代码]({R}/src/tflt/loopscope/analysis.py)|
|2|512 direct probe的NCA：step内中位数再样本中位数；10000/seed0；validity与条件子组单列|full14042用lm-eval原始choice loglikelihood；paired2000/20260710。三窗K2→K3/K3→K4共6主Holm，fixed-horizon两项另次family；cumulative只背景，不代替主检验|[runbook]({R}/docs/loopscope_phase2.md)|
|3|MMLU validation1531的H/KL/CEdrop；算术均值，subject分层joint2000/20260716；SHIFT/FLANK/CONSENSUS独立，域外ABSTAIN|该baseline-only分析不读取ACC/flip。后续历史outcome的完整family本轮未确认，不能套用选择器bootstrap|[runbook]({R}/docs/loopscope_phase3.md)|
|4|Qwen3-4B-Instruct/MMLU-Pro12032；目标gold隔离的prefix轨迹micro均值，category分层joint2000/20260717|同12032题outcome：高3−低3富集为主，paired2000/20260718；次表每窗gain/flip/exact McNemar、6窗Spearman的720排列。共享题目而非新题泛化；具体生成提取以历史outcome代码/绑定为准，本轮未复验regex|[runbook]({R}/docs/loopscope_phase4.md)、[outcome分析]({R}/src/tflt/loopscope/phase4_outcome_analysis.py)|
|5|4B-Base/MMLU validation1531；V1、multiwidth、relative-biphasic V2、angular诊断是不同版本，不把跨版本最高值当同一选择器；angular 1.7B/4B bootstrap seed分别20260716/20260722|test14042、lm-eval acc,none；Gate D高3−低3/每窗配对，joint2000/20260723、McNemar；Gate F四新增窗也2000/20260723，不与旧面板混池；Holm family本轮未确认|[runbook]({R}/docs/loopscope_phase5.md)、[D代码]({R}/src/tflt/loopscope/phase5_outcome_analysis.py)、[F合同]({R}/.planning/phase5/loopscope_phase5_gate_f_multiwidth_top4_outcome_handoff.md)|
|6|MMLU-Pro生成/replay与MMLU0/5shot prefix方案分支独立；V2/V3选择器joint2000/20260801、0.80频率门槛；D2P只8641条固定合格轨迹，不填充为全量|最终Gate O为MMLU5shot test14042，五cell，标准完整choice loglikelihood；统计代码seed20260803，完整次数/family本轮未确认，不能从selector借用。MMLU-Pro custom-extract/take_first又不同于后来的S2|[runbook]({R}/docs/loopscope_phase6.md)、[D2P]({R}/.planning/phase6/loopscope_phase6_gate_d2p_handoff.md)、[O代码]({R}/src/tflt/loopscope/phase6_mmlu5_gate_o.py)|
|7|三Base模型validation1531，57subject等权macro，within-subject joint2000/20260801，V3.1每模型独立|test14042 choice-loglikelihood；Gate E 35cell、F宽3补充；subject分层paired2000/20260803。合同明确multiple comparison未冻结，nominal单cell非确认性，不能自行补Holm并称历史规则|[科学合同]({R}/.planning/phase7/loopscope_phase7_scientific_contract.md)、[E]({R}/.planning/phase7/loopscope_phase7_gate_e_handoff.md)、[F]({R}/.planning/phase7/loopscope_phase7_gate_f_handoff.md)|

早期complete membership未闭合属于工程问题，不允许静默删题后称完整ACC；本页未对所有历史失败处理逐版本复验，不能将生成任务U计错规则一律套到这些teacher-forced实验。

## 3. Phase8–10：MMLU / ARC

|阶段/版本|数据、答案/GT、聚合|配对检验/CI/family|边界与证据|
|---|---|---|---|
|8 v1|MMLU test14042/57，plain5shot，完整字母continuation，原acc主、非length-normalized；校准validation512无gold|subject内paired10000/20260905；K2 Spectral−Loop四项主Holm，K4四项另次family；exact McNemar，micro主/subject macro附|完整18cell后计分；不是CoT解析。[合同]({R}/.planning/phase8/loopscope_phase8_contract_v1.md)|
|9 v1→v2|同MMLU/14042；在线方向可从本题prompt拟合，不用目标gold选方向；按历史ACC收敛窗口属条件探索|v2 K2/K3/K4各6项family；Online−Shared共18探索；10000/20260922。v1原为各10/探索30，不与v2混淆|v2为实际收敛合同。[v2]({R}/.planning/phase9/loopscope_phase9_contract_v2.md)|
|9 lag1追加|同题已见outcome，事后探索；原分母与continuation评分|6cell各两比较共12项Holm；paired10000/20260923；exact McNemar|不能当新held-out确认。[lag1合同]({R}/.planning/phase9/loopscope_phase9_gate_e_lag1_contract.md)|
|10 v1→v2|MMLU14042 micro acc选lambda；ARC test1172、25shot完整选项文本，主acc_norm、原acc附；原数据GT精确join|v2迁移14主、每数据集扫描126探索、策略45次family；exact McNemar；paired10000/20261002，MMLU按subject、ARC按题|v1的8/72/9已被v2更新，不能复用旧family；ARC结果前固定lambda。[v2]({R}/.planning/phase10/loopscope_phase10_contract_v2.md)|

## 4. Phase11

GPQA的S0/S1/S2、D7 S2-MMLU、D8/D9 final-only、D10/D14 whole-output、D13最终选择均见[S2专篇]({A}/报告/评分统计口径/S2历史规则与统计明细_v1.md)。Phase11 ARC仍为teacher-forced完整候选文本，主acc_norm；不能因与GPQA同阶段而称其使用S2。

D13采用人工+脚本、先保存选择后gold；旧S2纯脚本分数保留。首批D9/D11/D12每配置448，D10增补单列；可用原始输出范围有限，不能声称全部HPC历史完成语义重评。

## 5. Phase12原三基准：v1 / v2 /作者对照

共同数据为LogiQA2 test1572、MATH500、BBH6511/27原生任务文件；五组Native/LoopK2/C2/LoopK3/F3，完整42915输出。原生重复与已知源题面缺陷保留分母/标签，不能擅自修GT。LogiQA0shot、MATH0shot、BBH原生3shot CoT；题面/实际选项/答案域按发布包绑定。

|版本|提取/核验|失败、权重与统计|证据|
|---|---|---|---|
|v1严格|LogiQA独立Answer:(X)且括号必须；BBH原生the answer is及明确Answer/Final answer标记，选项/布尔/整数/括号序列等typed域；MATH最后完整braced boxed，损坏末box不回退，math-verify0.9.0等价|无答案/歧义/提取失败/规定timeout留N计错；gold工程错误显式报错。BBH27任务等权macro，micro附；三基准4比较各共12项Holm；bootstrap10000/20261026；LogiQA/MATH McNemar，BBH置换100000/20261027|[合同]({R}/.planning/phase12/loopscope_phase12_contract_v1.md)|
|v2用户修订主口径|迁移D13最终承诺语义，按任务类型放宽格式；复杂/冲突无gold人工审阅，typed答案/null先封存；MATH语义与任务约束见实际版本，不能照搬字母parser|固定c1先交16123部分，BBH各组覆盖不同，只配对交集、不称完整macro；最终Gate D全42915按v2主、v1敏感性，12项方案不变。已见v1后修订，属事后|[v2修订]({R}/.planning/phase12/loopscope_phase12_gate_e_scoring_v2_amendment.md)、[完整D报告]({A}/报告/phase12/gate_d_full_20261027T0902Z/REPORT.md)|
|作者方法对照 c1|LogiQA标签EM复用v2，另列完整返回文本与字母literal EM，不冒称原MRC分数argmax；MATH同最后box+PRM800K原grader；BBH关键词首次/末次两种paper-style adapter|固定16123部分，只描述配对交集delta，无CI/p/Holm，禁止挑高版；BBH作者完整parser未公开，不能称精确复现|[作者对照]({A}/报告/phase12/gate_e_author_match_c1_20261027_r1/REPORT.md)|
|BBH clean-EM c1|最后显式marker，清理Markdown/checkmark等；选择题取合法开头标号，附文不参与字母EM；非选择题清理后字符串精确相等，末答案无效不回退|5763已存输出，纯脚本无语义救回，完整分母各组不同；仅共同identity描述，无最终macro/显著性|[clean-EM]({A}/报告/phase12/gate_e_bbh_clean_em_c1_20261027_r1/REPORT.md)|

这四种版本不是可任意互换的“宽松评分”。特别是clean-EM附文不参与字母判定，而最终选择的未解决标签文本冲突应保留未决。

## 6. Phase12后续五基准：subset.scoring.v1

最终固定每组AutoLogi1000、SuperGPQA1000、Zebra1000、LiveCodeBench167、AIME30×8=240，共3407，五组17035。早期模块文档提出AIME30×64=1920，是被最终子集合同覆盖的旧规划，不可作为实交分母。

|基准|封存提取与实际评分|主指标/特殊限制|
|---|---|---|
|AutoLogi|作者末fence→末完整dict→末list，保留Python literal类型；隔离运行原生inputs_check及全部constraints|任意满足约束解可正确，非字符串EM；禁止宿主执行未知代码|
|AIME2025|最后完整boxed及明确终答须一致；0–999整数，前导零等价；不搜CoT裸数字/损坏末box|30题×8的平均accuracy，非pass@8、非投票；不能误报64次|
|ZebraLogic|最后完整JSON，solution按House/原生列映射，lower/strip，list-cell取首值|完整grid accuracy主，cell accuracy辅助；不是任一格正确就整题对|
|LCB v5|作者末两条含fence行之间代码；隔离public/private runner，所有case>0才pass|代码功能测试，非代码字符串EM；模型TLE与环境故障分开|
|SuperGPQA|主规则明确终答/末boxed/末行及4–10选项映射，冲突拒绝；忠实作者five-shot parser另封存并列|主与作者对照不可见成绩后切换；不是GPQA四选项S2|

来源：[评分器文档]({R}/docs/loopscope_phase12_followup_scorers.md)、[最终F合同]({R}/.planning/phase12/loopscope_phase12_gate_f_scoring_handoff_20261101.md)、[subset实现]({R}/src/tflt/loopscope/phase12_subset_scoring.py)。提取/验证都是确定性脚本，无人工/LLM裁决。gold按发布任务身份和rollout身份连接；抽样次数来自预定schedule，不从成功文件数反推分母。

**invalid是与普通错答不同的冻结状态**：本次C+W+I=N，31条评分异常保留；I>0的组主accuracy=null，仅给[C/N,(C+I)/N]数学界限，不叫实测ACC。不能把候选触发的verifier异常擅自变0，不能删分母或补函数改变规则。17组完整、8组bounds-only；不新增事后显著性family、不跨基准池化。见[F验收]({R}/.planning/phase12/loopscope_phase12_gate_f_acceptance_20261101.md)及[F报告]({A}/报告/phase12/gate_f_20261101T1400/REPORT.md)。

## 7. Phase13

原640题×6：GPQA128用S2；LogiQA256及BBH四任务各64用严格v1。随后用户授权明确最终选择重评分，固定N、人工/自动分开、U留分母按未判对计错并报上下界；它与Phase12评分器invalid=null不是同一种状态。最终又接受GPQA413/C2的完整选项文本修正，C2现63/128，62/128保守版保留。

原15比较的Holm family、bootstrap10000/20261102、BBH置换100000/20261103不变，新增C2−LoopK2只探索性单列。严格主结果/重评分/修正都有独立路径，不能覆盖合并成一个无版本ACC。详见[当前规则]({A}/报告/phase13/明确最终选择与统计口径_v1.md)与[复核]({A}/报告/phase13/gpqa_answer_audit_20261103_targeted/REPORT.md)。

## 8. 使用边界

工程缺失、模型无终答、解析歧义和原生verifier异常分别记录。分母、样本身份、答案区域、parser、聚合权重、统计family任一改变，都应单列版本和可比性限制。没有证据的seed/family在本索引为未确认，不用相邻阶段推断；后续实际复现须读取对应最终run元数据。本次没有为完整性而重开历史实验。

返回：[历史总索引]({A}/报告/评分统计口径/历史阶段评分统计口径索引_v1.md)。
''')
