# SuperGPQA：作者 five-shot 的 CoT 事实与 Qwen 对齐边界

2026-10-27；A_QWEN_ALIGNMENT 有界只读子任务。结论：**可采用作者原生五例构成 5-shot CoT 准备；只能称 shot/CoT 设置对齐，不能称已证明使用 Qwen 报告同一精确模板。** 不需要自造任何测试题解。

## 证据的适用层次

| 命题 | 直接证据与结论 |
|---|---|
| Qwen3 报告要求 SuperGPQA 5-shot CoT | **已证实**：`2505.09388v1` §3.3 Pre-training Evaluation 的 General Tasks 将 SuperGPQA 明列为 `(5-shot, CoT)`，上下文明确为 pre-trained Base 模型。 |
| 作者 five-shot 文件实际包含 CoT | **已证实**：逐例阅读全文，五例都有解释或公式推导，再给最终选项；不是从文件名或 shot 数推断。 |
| 旧包 examples.jsonl 的 assistant_message 保留了这些 CoT | **已证实**：五条与固定作者 YAML 经一次 Python format 后抽取的对应回答段逐字相同。 |
| 五例与完整 SuperGPQA 测试题隔离 | **已证实（题面直接比较范围）**：每例对 26,529 条 gold-free problem 精确比较及 NFKC/casefold/空白规范化比较，均 0 重叠。该检查不等于语义去重或训练污染审计。 |
| Qwen 官方具体使用这五例、同顺序、同模板、同 roles | **未证实**：本轮检查的官方报告和代码/文档范围未找到该绑定；不得由报告的 benchmark 引文推断精确相同。 |
| 报告的 Base 设置可直接当作 2507 模型的官方复现 | **不成立为已验证声明**：报告 §3.3 的模型/评测层是 Base；当前项目即使按用户要求采用 5-shot CoT，也仍是当前模型的迁移实验准备。 |

Qwen primary source：[Technical Report v1 §3.3](https://arxiv.org/html/2505.09388v1#S3.SS3)。该节只给评测集合与 few-shot/CoT 设置，并称对照模型使用同一评测流程；没有列 SuperGPQA 的具体 demo 文本、顺序、option 排列或角色序列。本轮不把 §4.6 的后训练采样参数移植到 §3.3，也不从 `5-shot` 推导每题独立生成次数为 1。

## 作者五例内容的直接核验

固定来源：`SuperGPQA/SuperGPQA@e31e8bf3e7089aef808be5ddecafd4538dee6e41`，`config/prompt/five-shot.yaml`。来源链接：[固定作者模板](https://github.com/SuperGPQA/SuperGPQA/blob/e31e8bf3e7089aef808be5ddecafd4538dee6e41/config/prompt/five-shot.yaml)。五例共同有明确的 step-by-step 起始语、实际中间推理、独立最终 `Answer:` 行。

| 原始顺序 | 题目主题 | 实际 CoT 内容 | rationale 词数（含起始语，不含最终 Answer 行） |
|---:|---|---|---:|
| 1 | 折射望远镜角放大率 | 解释两透镜焦距和等于间距，求另一焦距，再取焦距比。 | 72 |
| 2 | 望远镜与瞳孔集光能力 | 说明面积随口径平方变化，写面积比、单位换算与数值计算。 | 74 |
| 3 | 短周期彗星来源 | 根据来源带与轨道平面分布联系解释选择。 | 63 |
| 4 | 肥皂泡颜色 | 用薄膜两表面反射、相长/相消干涉解释现象。 | 69 |
| 5 | 微波炉功率 | 指明电功率公式，再代入电压、电流完成计算。 | 82 |

这证明存在 CoT 示范文本，不声称本 Gate 对五段推理做了额外科学正确性裁决。旧五例、原生答案、措辞和顺序都保持原样；没有使用测试 gold 生成、扩写或改进示例。

重新直接检查的来源是旧包 `supergpqa/examples.jsonl` 与 `supergpqa/inference.jsonl` 的题面；没有打开该测试集 `scoring.jsonl` 或任何模型 outcome。机器证据：

`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_qwen_alignment_20261027T065936Z/supergpqa_evidence/author_five_shot_evidence.json`

该证据含 5 条逐项检查、固定作者版本、26,529 分母、0/0 重叠、原回答段直接相同及 `QWEN_REPORT_EXACT_TEMPLATE_IDENTITY=UNVERIFIED`。

## 精确可实施的 author-native 渲染

只读原生 literal-block 模板，用 YAML 的 block 内容，不把 `prompt_format:`/缩进传入模型。构造当前题的原始字符串：

```python
question_with_options = question + "\n" + "\n".join(
    f"{chr(65 + i)}) {option}" for i, option in enumerate(options)
)
prompt = native_five_shot_literal_block.format(question_with_options)
```

对 template 调用 **一次** `.format(...)`，以处理作者公式中的双花括号；不能对填入后的完整字符串再次 format。`question` 和 `options` 直接来自无 gold 的输入；选项顺序保持原生，实际 4–10 选。模板已经包含五个原生问答、当前题 `Question:` 槽和末端 CoT cue，全部原样保留。不要只用 five 个 `assistant_message` 重新拼一个自创 header，也不要用当前测试答案完成末端 cue。作者数据加载链：[infer/data_loader.py](https://github.com/SuperGPQA/SuperGPQA/blob/e31e8bf3e7089aef808be5ddecafd4538dee6e41/infer/data_loader.py)。

作者 source 的 roles 有两条清楚不同的路径：

- Base backend 直接对整个 packed prompt 做 plain completion tokenization，无 chat role 模板。
- Chat backend 在空 history、无显式 system_prompt 时，把**完整 packed prompt 作为一个 user message**，然后调用 tokenizer 原生 chat template，`add_generation_prompt=True`。五个演示对在该 user 文本内部，不是五轮真实 chat history。

对应固定源：[hf_causallm_base.py](https://github.com/SuperGPQA/SuperGPQA/blob/e31e8bf3e7089aef808be5ddecafd4538dee6e41/infer/models/hf_causallm_base.py)、[hf_causallm_chat.py](https://github.com/SuperGPQA/SuperGPQA/blob/e31e8bf3e7089aef808be5ddecafd4538dee6e41/infer/models/hf_causallm_chat.py)、[build_conversation.py](https://github.com/SuperGPQA/SuperGPQA/blob/e31e8bf3e7089aef808be5ddecafd4538dee6e41/utils/build_conversation.py)。

因此 parent 若给当前 chat 模型物化 author-native 包，应存一个 user_message 内的完整五例文本，再用对应 tokenizer 的原生 chat wrapper。改成五组 user/assistant 外加测试 user 的 11 条 message 是另一个 role 表达，不能称作者原样。Qwen 报告自身的 exact role wrapper 没有在已核材料中给出，此处只能明确证明 author-native role 路径。

## Qwen 官方精确模板的查找范围与缺口

本轮检查 report v1 §3.3 及 appendix 的公开文本定位、官方 `QwenLM/Qwen3` README/`eval/README.md`、`eval/configs` 与 `eval/data` 的目录元数据、官方文档入口，并做限定 Qwen 官方来源的 SuperGPQA/prompt/five-shot 检索。`QwenLM/Qwen3` 现场版本由官方 commits atom 与 tree HTML 的 `currentOid` 一致给出：`7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e`。固定 `eval/README.md` 的已支持 benchmark 表只给 ARC-AGI，未提供 SuperGPQA 精确示例；不读取其 `output/` 或 `eval_res/`。

官方代码参考：[固定 eval README](https://github.com/QwenLM/Qwen3/blob/7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e/eval/README.md)。证据文件在新 root `supergpqa_evidence/`：`qwen3_report_v1.html`、`qwen3_commits.atom`、`qwen_eval_README_pinned.md`、目录 HTML 与 `qwen_official_prompt_search_scope.json`。一次 GitHub REST commits 请求返回 403 rate-limit；随后只用官方公开 atom/tree 文本取得 revision，没有使用凭据、浏览器或 Git 命令。

这些是有界已查范围，不能据此证明全网/所有历史官方附件绝对没有发布模板。最少未闭合证据是：**Qwen 官方可定位的精确 SuperGPQA prompt/demos/角色序列，或明确声明其直接复用上述作者 five-shot 文件的来源**。该缺口不妨碍按用户授权准备作者原生 5-shot CoT，但必须标记：

```text
prompt_shots=5
cot_demonstrations=AUTHOR_NATIVE_CONFIRMED
author_template_revision=e31e8bf3e7089aef808be5ddecafd4538dee6e41
shot_cot_alignment_to_qwen_report_3_3=CONFIRMED
qwen_same_demos_exact_template_and_roles=UNVERIFIED
supergpqa_rollouts_n=NOT_REPORTED_IN_CHECKED_REPORT_SCOPE
```

本任务只新增本证据报告与授权新 evidence 目录；旧 followup 包只读。没有物化或修改新 inference 数据、改变 scorer、生成预测、提交 Git/OSS 或发送 Gate 终态；由 parent 整合新的 revision 与终态。
