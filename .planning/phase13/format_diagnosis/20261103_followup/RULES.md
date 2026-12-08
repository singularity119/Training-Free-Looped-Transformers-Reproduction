# 格式失败追加诊断规则 v1（先冻结，后gold核对）

2026-11-03。授权为phase13 control顶部有限追加；原实验/评分保持不变。分析者在原Gate D已见gold及成绩，因此不能称本次分析是历史完全盲评；本次程序归因阶段不加载gold，先保存全部诊断，再另一步只核对可恢复答案。规则不按gold正确性增删。

扫描全部3840 sealed/raw，重点分母2226严格失败。保留benchmark、arm、原status、truncated及每条raw指针。实际prompt从本次恢复pool和Phase12 inference按identity读取；不从历史结果推断prompt。

机械归一化仅用于本次诊断：NFKC/HTML实体/空白；去Markdown强调、反引号、行首标题/列表/引用标记及装饰性emoji/variation selector；去末端句号/逗号/感叹号/分号；支持完整boxed单字母/布尔值。不改选项含义、不按gold选候选。

候选证据：全输出的明确Answer/Final answer/So the answer is行（允许上述排版修饰）；最后非空段的The correct answer is/Therefore the answer is等明确结论；最后非空行如果单独是选项字母/括号字母/boxed/布尔或精确选项文本，也作为终答证据。引用原文并记行号。不遍历推理中的任意字母当答案。

候选须映射到公开answer_spec或GPQA/LogiQA选项：独立字母、字母+完全匹配选项文本、唯一匹配选项文本、True/False。字母与选项文本明确对应不同选项时记真实字母/文本冲突。字母后非精确匹配的解释、多个可能字母、未知payload不凭语义猜测，进入未确定；人工只读核查可在无gold的review记录中补充原因，不能用gold挑答案。

互斥归因顺序：
1. frozen_success：原提取成功，保留，仅作全量扫描参照。
2. conflicting_explicit_answers：两个以上不同的可识别明确候选，或字母/选项文本矛盾；原文复核区分真实改答与引用/假设，不能自动取最后一个。
3. unresolved_payload：至少一个明确候选payload无法无歧义规范化，保留未确定。
4. same_answer_format_disagreement：原ambiguous_final但所有候选规范化为同一答案；属于parser将状态/格式差异视为歧义。
5. clear_format_variant：全部候选一致且可恢复，原parser拒绝；再按缺括号、Markdown/emoji、marker/选项文本等机制分层。
6. truncated_no_supported_final：截断且没有规则识别的明确终答；不声称模型从未在推理里猜过答案。
7. unresolved_no_supported_final：未截断且规则未识别终答，需原文核查。只有人工读全文确认无终答才归为no_final_answer；否则保持未确定或记录明确非标准结论，不扩展自动parser。

恢复率不是正确率。仅候选唯一且证据闭合的clear_format_variant与same_answer_format_disagreement可在第二步用既有gold_mapping核对；不输出替换主表的“新准确率”、不改15比较。成功样本不重新打分。重复候选一致和真正冲突分别统计。报告明示自动规则覆盖边界及人工复核量，典型例子按stratum/category/arm固定顺序首条选择，并展示真实冲突/无答案反例，不挑有利样本。
