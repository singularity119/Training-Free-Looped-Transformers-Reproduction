# 五基准准备合同提案（非推理授权）

2026-10-27；executor `01a1774f-378d-71b2-94bf-2e20e43cd776`。权威边界为本阶段control与extension handoff，原三基准合同及C/D不变。

## 已闭合的准备范围

AutoLogi完整EN1575/CN883都准备，保持原lang与normalized_language区分；后续按语言/augmentation group/难度如何报告未冻结。AIME只2025两卷各15，题目原序与30整数答案范围闭合；不混入其他年卷。SuperGPQA作者完整26529，4–10原生选项、285子领域，没有Diamond替代或难度过滤。

planning已选择Zebra作者grid_mode/test1000主包；mc_mode/test3259仅独立辅助资产，不合为4259独立题。planning已选择LCB官方config v5/test5完整167；3个日期越界成员保留，164严格时间窗只有membership参考，累计880与v6/latest不纳入。官方loader映射和实际日期为直接源证据；Qwen报告精确membership均未确认，不以本次准备选择冒称精确复现。

数据、gold/评分资产和公开示例分离，保持原题/选项/身份/原序及所有重复。各bench来源、revision、license/访问状态和明确prompt/scorer提案在三份有界报告：`gate_a_followup_logic.md`、`gate_a_followup_knowledge.md`、`gate_a_followup_livecodebench.md`。总表、真实OSS路径/回读与源异常详见外层中文交付报告。

## Ready prompt / scorer 的实际状态

| 数据 | prompt提案 | scorer准备与验证范围 |
|---|---|---|
| AutoLogi | 原生完整prompt，含逐题格式例，不额外fewshot | 作者inputs_check+全constraint_list；safe literal提取合成检查；2458验证程序静态语法检查，未host执行；20秒作者/25秒外层提案，Python3.12.14+stdlib/tqdm4.67.1 |
| AIME2025 | 固定OpenCompass原生0-shot boxed提示 | 单个0–999整数exact-match提案10合成case；原始单位注解保留scoring、canonical另列；纯规则与当前含LLM cascade的作者路径不同，尚需选择；每题外层5秒提案 |
| ZebraLogic grid | 作者ZEBRA_GRID原生模板和1个solved demo，空格结构来自公开占位表 | 作者last complete JSON、lower/strip cell比较；full-grid为主、cell为辅；合成验证；Python3.12.14 stdlib、每题外层5秒提案 |
| LiveCodeBench v5 | 作者generic chat Python system+user，stdin/functional按原starter区分 | 固定作者代码/依赖和6秒per-case/7*Ntests+5外层规格；提取/源码AST/资产静态检查；私有测试保留opaque，未host解码或执行；隔离runtime待实测 |
| SuperGPQA | 作者zero-shot精确模板；5-shot仅独立未选参考 | 作者last-line后全文label/text fallback源码已核；canonical输出subset7合成case；没有声称完整fallback/timeout接入已验证；忠实作者或严格final规则仍待选择 |

这些参数是可实施评分规格和作者事实，不是正式采样/资源/科学合同。下游可在模型推理前统一冻结最终口径，不能看新测试outcome再选择提取器、预算或样本。

源异常/失败不能删分母：AutoLogi合法解不唯一且双语/增广有组关系；AIME原生度单位注解只作搬运规范化；Zebra公开镜像缺gold而作者公开源有完整gold，未绕过访问；LCB日期与report描述不一致，source许可声明有差异；SuperGPQA相同题干两组但选项不同。完整源记录与标签原样保留，不做科学修补。

## 最少待冻结项

后续五基准的模型/五组矩阵、角色与chat模板、生成长度/采样次数/seed/温度、资源及统计family均未授权，不继承当前C配置。AIME pass@1、多次采样均值、pass@k或majority不能混称。原Qwen3-4B不等于Instruct2507。

正式评分尚需：AIME纯整数口径选择、SuperGPQA fallback语义选择；AutoLogi/LCB隔离执行镜像及真实合成执行验证；各任务timeout和工程失败记录接入。代码执行只在未来批准的隔离环境进行，宿主不运行未知生成代码/数据程序。材料准备不等于这些准入已通过。

本支线只请求数据/协议准备验收，不推进推理、不碰C runtime/scorer/launcher、D14或旧资产，不修改planning-owned control/plan/handoff。
