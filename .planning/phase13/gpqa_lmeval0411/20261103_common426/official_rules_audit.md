# lm-eval-harness v0.4.11 GPQA zero-shot CoT规则独立核查

2026-11-03。只读本次已下载的`source/lm_eval/`文件及现有本地prompt/runner源码；未新增网络请求、模型执行或评分改动。源码获取/tag真实性凭主执行线程保存的下载绑定，本子任务不另行联网复验。

## 1. 精确任务与范围

`tasks/gpqa/cot_zeroshot/gpqa_main_cot_zeroshot.yaml:2–4`定义dataset_name=`gpqa_main`、include=`_gpqa_cot_zeroshot_yaml`、task=`gpqa_main_cot_zeroshot`。不是Diamond，也不是few-shot。

继承文件`:1–10`为Idavidrein/gpqa、generate_until、process_docs、validation_split=train（源只有train）、doc_to_target=answer；`:30`num_fewshot=0；`:31–36`exact_match，aggregation=mean，ignore_case=true、ignore_punctuation=true。必须完整分别报告strict-match和flexible-extract，不能以效果选其中一个。

## 2. strict-match精确规则

YAML`:12–16`：RegexFilter，pattern=`(?<=The answer is )(.*)(?=.)`，随后take_first。

`filters/extraction.py:18–31`默认group_select=0、fallback=`[invalid]`，直接re.compile而无flags，因此**The answer is必须此大小写**；并未在该filter开启ignore_case。`:43–54`findall后取第一match，提取结果strip；找不到返回fallback。

- 不是匹配`Final answer:`，不要求末行，不识别语义改答，也不拒绝多个答案。
- `.*`同一行内贪婪，不跨换行（未DOTALL）。同一行有多个The answer is，第一匹配可能吞入后面的全部文本；不能笼统说“只取第一个字母”。
- `(?=.)`只是要求捕获后还有任意一个非换行字符，**不是要求句号**。末尾字符可以被留在捕获外；例如无末句号的`The answer is (B)`通常捕获`(B`，后续ASCII标点删除仍能变成b。裸`The answer is B`可捕获空字符串，不应修正官方规则。
- `TakeFirstFilter`（selection.py:19–23）取的是每题多次生成列表的第一个response，**不是再次选择文本内第一个答案**。本次每题一条raw，仍保留该步骤定义。

## 3. flexible-extract精确优先级

YAML`:17–24`：MultiChoiceRegexFilter，group_select=-1、ignore_case=true、ignore_punctuation=true，主regex=`(\([A-Z]\))`，随后take_first。

`extraction.py:223–233`按以下顺序短路，不将三层候选合并再按文本位置排序：

1. **主regex**：原文中找所有大写ASCII括号字母`(A)`至`(Z)`，取最后一个（group_select=-1）。大小写和标点开关不影响这个主regex；小写`(b)`不匹配。主regex没有限制ABCD，若最后是`(Z)`，返回Z对应字符串，直接metric计错，不fallback。任何推理/选项列举中括号大写都可触发，不要求最终承诺。
2. **选项文本fallback**：只有主regex全无match才进入。每项`doc['choices']`先strip，再lower，再删除Unicode类别以P开头的标点（`:176–193,205–215`）；response也同lower/P类标点删除。把规范化选项逐项re.escape后用`|`构造regex，在全文找匹配，取最后匹配并映射括号字母。不是全词或全行匹配，没有词边界，不理解否定/撤回；同位置重叠由正则alternation的选项顺序决定。规范化重复文本的字典映射被后一个标签覆盖，不能私自消歧。空规范化文本也须如实保留官方行为，不能过滤掉改变实现。
3. **冒号+字母fallback**：再无匹配才在原文匹配`:[\s]*(A|B|C|D)`，取最后一个；不lower、不删标点，无字母后边界。因而`Final answer: B`可以匹配，`: b`不能；`: Based ...`也可能取B。并非任意裸字母末行解析器。
4. 全失败返回`[invalid]`。

`find_match`在`:163–174`会strip选中的match，但不会作语义检查。因此“flexible”是多级语法fallback，不等于本项目《明确最终选择v1》人工语义裁定。尤其早前一个`(A)`优先于后文明确的`Final answer: B`，因为第一层已有match就不再执行第三层。

## 4. exact_match的规范化边界

`api/metrics.py:210–242`：本任务选项只启用lower及**ASCII** `string.punctuation`删除，然后逐字符串严格等号比较并求均值。不是Unicode P删除；Unicode标点只用于flexible第二层选项文本匹配。未启用ignore_numbers、regexes_to_ignore。

metric **没有strip、空格压缩或换行处理**。尽管两提取器通常已strip匹配值，标点删除后新显露的边缘空白仍保留，例如`( B )`去标点后是` b `，不等于target `(B)`规范化后的`b`。忠实CPU移植不能额外strip来“修好”它。fallback `[invalid]`经metric变invalid并计错；全部426分母保留，不删除提取失败样本。提取非invalid但得到超域或整句文本的记录应与“无match fallback”区分，不统称解析成功字母。

## 5. 官方选项预处理及本次适配边界

`tasks/gpqa/cot_zeroshot/utils.py:7–14`的preprocess顺序：

1. None→单空格；否则strip。
2. 精确子串` [title]`→`. `。
3. `re.sub(r'\[.*?\]', '', text)`删除方括号段，未DOTALL。
4. 一次`replace('  ', ' ')`；不是反复压缩全部空白，不清理tab/newline，也无末尾第二次strip。

官方process_docs`:19–27`从Incorrect1/2/3、Correct组成列表，对这些文本逐项preprocess，再random.shuffle，使用`choices.index(preprocess(Correct Answer))`决定target。该utils没有自己设置seed；运行框架的全局RNG影响shuffle，不能把用户本次20261008的排列说成官方默认排列已一致。若预处理造成重复选项，官方index选第一个，而flexible的转换字典重复key取最后一个，这是源码实际行为，不能擅自修复。

**本次授权适配**：只能对每道题实际展示的A/B/C/D选项文本逐项调用官方preprocess，保持现有顺序；doc['choices']使用此结果，reference用既有冻结gold字母括号化。不能再次调用process_docs/random.shuffle，否则已经生成raw的字母意义与gold会脱离实际prompt。也不能仅传未经官方preprocess的原始选项，因为flexible第二层fallback会受方括号等内容影响。

这个做法忠实套用官方filter/metric与文本预处理，同时有意不重演官方数据排列/target重建。主执行应列出preprocess改变项及可能重复/空文本情况，明确原gold保持实际题面标签的理由。即使无碰撞，也只能证明本面板该边界未触发，不代表原始官方prompt运行一致。

## 6. 与本次生成条件可比性

|项目|官方task配置|当前Phase13已有raw|结论|
|---|---|---|---|
|任务|Main zero-shot CoT|GPQA Main，同源canonical身份及既有选项|任务类型相符，当前为426共同子集|
|prompt|What is the correct answer to this question:…，Choices，(A)…，Let's think step by step:|Question/Options、A.格式，Answer: Let's think step by step.，额外要求Final answer: (X)|**明确不同**；strict要求The answer is与本次显式Final answer指令不一致|
|chat|YAML只定义doc_to_text，未绑定本次原生chat运行CLI|当前Instruct原生chat输入|不能由YAML单独声称chat wrapper一致|
|选项|preprocess+random.shuffle，target重新index|保持已经生成时实际选项，冻结20261008原全量顺序|评分适配不重新shuffle，非完整官方数据管线重放|
|解码|do_sample=false、temperature0、until `</s>`；此YAML未显式8192上限|greedy、8192、native EOS ids、显式use_cache|greedy同类；stop和预算合同不能称完全相同|
|评分|两个官方filter+exact_match|本次对同2556既有输出事后套用|可称v0.4.11评分规则事后重评分，不可称完整lm-eval或TFLT生成复现|

当前prompt证据：本地`src/tflt/loopscope/phase11_data.py:31–32,105–124`；Phase13复用renderer并核prompt/token在`phase13_runner.py:111–119`；generate native EOS/8192在`:156–158`。不因新评分结果改变这些既有生成条件。


## 7. 主评分脚本静态复核（不重新执行评分）

已直接读取本目录`score.py`和`verification.json`。在本次已固定输入/字母gold合同下，未发现filter或metric工程误用。

- `score.py:6–16`按AST载入官方RegexFilter、MultiChoiceRegexFilter、TakeFirstFilter及preprocess函数本体，仅删除注册decorator，提供原模块需要的re/sys/unicodedata；抽象Filter替换object不改变本次各类实际调用路径（RegexFilter自有初始化，MultiChoice调用Regex父类，TakeFirst自有初始化/apply）。未重写提取regex执行逻辑。
- `:21–25`两filter参数对应YAML，strict未误加ignore_case；flexible group_select=-1且两开关仅由官方类解释；take_first为原类调用。输出保留原字符串，未人为截成ABCD。
- `:19–20`的标量metric由lower加ASCII string.punctuation translate实现，与官方本任务启用选项一致；`exact`直接比较，无strip、空白压缩或额外数字处理。每样本bool求和/n与官方exact_match均值等价。脚本未启用本任务未要求的regexes_to_ignore/ignore_numbers。
- `:36–44`从冻结共同2556 rows读raw，校验identity+cell_key；对既有展示选项逐项官方preprocess，未shuffle。既有gold字母直接括号化，在实际选项坐标计分。此为明确的数据管线适配，不是假装重建官方process_docs。
- `:44`同时记录fallback_invalid和unusable_answer，保留主regex匹配到(Z)等超域输出而计错，不将其悄悄转入下一fallback或改判。`unusable_answer`是项目诊断附加列，不冒充官方metric字段。
- `:47–48`另算未经preprocess的实际文本视图仅作敏感性；主评分始终采用官方preprocess，不按结果择优。
- 现有verification记录102个identity的选项文本被preprocess改变，5个identity处理后出现重复选项，35个pair的flexible输出相对未preprocess视图发生变化。该5题仍保留原实际gold，未用官方process_docs的first-index规则改标签；必须在主报告披露这正是“只套官方评分、保留既有实际题面”与完整新生成官方任务的边界。不能将重复选项简单删掉或另做人工消歧。
- 六组合各N426，both filters均全量计算；C2/Loop按identity配对，未追加显著性family。已有6个合成例及metric空白检查与上述规则相符。本子任务是独立静态审查，不声称再次逐条执行官方评分或核验所有题的gold来源。

当前未发现应修改评分脚本的错误。报告应坚持“v0.4.11规则事后重评分”，尤其说明flexible不等于最终意图、strict与本次Final answer提示不一致，以及选项preprocess/重复文本的实际适配边界。
