# Gate A followup：AIME2025 与 SuperGPQA 准备证据

2026-10-27；bound executor 的有界 CPU 数据子任务。当前五新 benchmark 的模型、配置、token 预算、采样、资源和统计均未冻结；此文不改变原三基准 C/D 合同。

产物根：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/`。只写自己的 `aime2025/` 与 `supergpqa/`。仓库仅新增 `src/tflt/loopscope/phase12_followup_knowledge.py` 和本报告；Git 集成、OSS 发布、终态由 parent 负责。本子任务没有执行下载源码、未知生成代码、模型、GPU、HPC、SSH、VPN、调度、浏览器 UI 或权重下载。

## 已准备的完整范围

| benchmark | 主来源/固定版本 | config / split | 实际 N | identity |
|---|---|---|---:|---|
| AIME2025 | `opencompass/AIME2025@a6ad95f611d72cf628a80b58bd0432ef6638f958` | `AIME2025-I/test`、`AIME2025-II/test` | 15 + 15 = 30 | source config + 原始题序；原生文件无 ID 列 |
| SuperGPQA | `m-a-p/SuperGPQA@4430d4458112c7d4497fdcf94d7cc223313d6acf` | `default/train`，原文件 `SuperGPQA-all.jsonl` | 26,529 | 原生 `uuid`，26,529 个唯一值 |

两套各有 `raw/`、`inference.jsonl`、`scoring.jsonl`、`examples.jsonl`、`source_metadata.json`、`audit.json`、`consumption_check.json`，并有 `scorer_assets/` 最小独立评分资源。Hub split/config 由 datasets-server `/splits` 实时回读，均无 pending/failed。SuperGPQA 的 Hub `train` 是官方完整发布评测池，不是本项目训练授权；没有替换成 GPQA/Diamond，也没有按难度过滤。

来源：[OpenCompass AIME2025 数据卡](https://huggingface.co/datasets/opencompass/AIME2025)、[作者 SuperGPQA 数据卡](https://huggingface.co/datasets/m-a-p/SuperGPQA)、[SuperGPQA 作者代码](https://github.com/SuperGPQA/SuperGPQA)。SuperGPQA 作者代码固定 `e31e8bf3e7089aef808be5ddecafd4538dee6e41`；其仓库内 26,529 行数据与 HF 主来源逐行直接相同。

## AIME2025 的来源、格式与评分边界

OpenCompass 是 primary evaluation distribution，**不是 MAA 原始考试发行**。MAA 官方公告确认 2025 AIME I 为 2 月 6 日、II 为 2 月 12 日；本次没有独立取得 MAA 原始答案 PDF 来声称逐字原卷认证。OpenCompass HF card 声明 MIT；该声明不能代替 MAA 对底层考试题的另行授权，原始题版权需继续归属 MAA。公开数据准备没有因许可文档不完整而删除或替换题目。来源：[MAA 官方公告](https://maa.org/news/aime-thresholds-are-available/)。

完整 30 个答案同时与作者发行 `math-ai/aime25@563bb8404243c5f09de6ec262f2db674fe5bce9b/test` 按原题序直接核对，整数值 30/30 相同；题面 LaTeX 排版不同，精确及本项目 NFKC/casefold/空白规范化字符串均没有相同项，因此没有混换两个发行的题面。另保留 MathArena 作者 `aime_2025@c94da77eb22bbd6439e62a323bec18493a421302/eval.yaml` 作为两套各 15 题、整数 0–999 域的独立公开作者范围说明，不把其 train split 当本次 membership。来源：[Math-AI 作者发行](https://huggingface.co/datasets/math-ai/aime25)、[MathArena 作者范围](https://huggingface.co/datasets/MathArena/aime_2025/blob/c94da77eb22bbd6439e62a323bec18493a421302/eval.yaml)。

OpenCompass II 第 5 题原生答案带 LaTeX 度单位；`scoring.jsonl` 原样保留 `answer`，另外仅搬运其整数部分生成三位 `canonical_answer`，并由上述独立 30 题整数核对闭合。audit 仅列该题 identity 与注解类型；具体 gold 值只在 scoring/raw。30 题没有原文或规范化重复，全部保留。

ready `user_message` **逐字采用固定 OpenCompass 源码的 0-shot 模板**：`{question}` 后换行，接 `Remember to put your final answer within \\boxed{}.`。源码 revision `7562df9959e000bbf6eb5e2173ebd45fa2a28fa3`，路径 `opencompass/configs/datasets/aime2025/aime2025_cascade_eval_gen_5e9f4f.py`。没有自行附加 think-step、长度、three-digit 或示例指令。`examples.jsonl` 为空；prompt 是供后续冻结的 ready proposal，不授权推理。

该 OpenCompass 当前配置的评分是 `MATHVerifyEvaluator` 后接 `GenericLLMEvaluator` 的 cascade。本任务只保留参考源码，**未采用、未执行 LLM judge**；独立提供 `aime_integer_final_v1_proposal`：最后完整 braced boxed 或明确最终 `Answer:` 行中提取单个 0–999 十进制整数，前导零等价，拒绝负数、小数、分数、多答案和裸 CoT 数字。纯 stdlib，Python 3.9.6 本地验证；后续目标建议 Python 3.12.14，独立 CPU worker 每题 5 秒 wall-clock 截止，timeout/缺失/歧义/格式失败均留分母计错并列原因。这是**待选择的纯规则口径**，不能称复现官方 cascade 分数。来源：[固定 OpenCompass 配置](https://github.com/open-compass/opencompass/blob/7562df9959e000bbf6eb5e2173ebd45fa2a28fa3/opencompass/configs/datasets/aime2025/aime2025_cascade_eval_gen_5e9f4f.py)。

AIME 的三位整数是答案域/规范输出，不等于必须对一个 completion 采样三次。单次 completion 的 accuracy/pass@1、重复采样后估计的 mean pass@1、pass@k、majority vote 必须区分；本 Gate 没有选择样本次数、seed、温度或 8192/更长预算。Qwen3 原版 4B 与 `Qwen3-4B-Instruct-2507` 是不同模型，不能把原报告数字直接视为 2507 的复现目标或此项目 outcome；本任务未读取任何项目模型预测来调规则。

## SuperGPQA 完整范围与原生协议

26,529 条覆盖 **13 discipline、72 field、285 subfield**。原生选项数分布：4选438、5选204、6选280、7选441、8选683、9选1,325、10选23,158。全部 `answer_letter` 在实际合法域内，全部原生答案文字等于对应原生选项，0 mismatch；0 重复选项内容行。题干有 2 组精确/规范化重复（每组两条），加入完整选项后没有相同记录；保留全量分母及每条原生 UUID，不做去重。

`inference.jsonl` 只保留题面/选项/identity/source顺序/合法标签域和 ready message；difficulty、is_calculation、discipline/field/subfield 与 gold 只在 `scoring.jsonl`。选项顺序未变。来源许可 ODC-BY，并明确第三方内容来源的许可及归属仍适用；原始 README 的引用来源清单完整保留，不据总许可推断底层版权转移。

ready message 直接按作者 `config/prompt/zero-shot.yaml` 与 `infer/data_loader.py` 渲染：作者的英文单选指令加原题及 `A) ...` 到实际最后标签；没有添加 subfield，未改变作者模板中 A–J 的通用声明。原生 five-shot 模板完整保留为**未选择的独立参考**；`examples.jsonl` 抽取其中 5 个原生示例并标记 `REFERENCE_ONLY_NOT_SELECTED`。5 个示例与全部 26,529 测试题经原文和 NFKC/casefold/空白规范化直接比较，重叠均为 0；没有从测试池挑 shot。其他新 benchmark 的跨套重叠由 parent 整合检查。

作者 `eval/eval.py` 的 zero-shot 标量评分顺序已核：三个标签 regex 先查最后一行，再查全文；没有标签时三个选项文字 regex 先查最后一行，再全文，映射原生选项下标，最后与 `answer_letter` 精确比较。作者代码以 A–J 为全局解析域，而本数据每题合法域为 4–10；全文 fallback 可能拾取较早表达，所以**忠实作者 fallback 与严格最终承诺解析的选择仍需后续冻结**，不能默默沿用旧 LogiQA/BBH v2。作者每次 regex 采用 `timeout_decorator.timeout(5)`；原 requirements 并未完整固定 scorer 依赖，不能称完全锁定可运行环境。

评分资产包含作者 eval 源码、两个原生模板、AUTHOR_LICENSE、来源 revision、作者 requirements 参考；最小 adapter 依赖提案 `timeout-decorator==0.5.0`（PyPI 发行存在已核），其余标量解析可用 Python 3.12.14 stdlib，不要求 pandas/Excel/GPU。全题外层 5 秒 CPU 隔离截止是待冻结的有界执行提案；采用原作者每-regex-5秒语义时需明确它与全题截止的差异。没有安装或执行整个作者评测工程。当前只用自写 canonical-output 子集 parser 对自造样例完成 CPU 检查，**不冒称完整作者 fallback/timeout 回归已通过**。

## 工程验证、失败及交接

两套 `consumption_check.json` 直接回读证明：全原生 membership、原序、输入/gold identity join、唯一 ID、原题及原 gold 保持、作者 prompt 精确渲染、gold/难度分类字段不入 input。`source_metadata.json` 只含来源/版本/计数/格式/协议，无具体题 gold/solution。当前数据已准备；完整 scorer 接入与 timeout-path 回归属于后续 Gate。

验证命令与退出码：

```text
PYTHONPATH=src python3 -m tflt.loopscope.phase12_followup_knowledge --root <root>
  首次 exit1：遇原生度单位标签；未生成 inference/scoring，失败日志保留
  修复搬运规范化后 exit0：30 + 26529 完整产物
  随后 source-aligned prompt 由同模块 AIME_PROMPT 更新并直接全量核对
PYTHONPATH=src python3 -m tflt.loopscope.phase12_followup_knowledge --help
  exit0
PYTHONPATH=src python3 -c '<import synthetic_checks; call synthetic_checks>'
  exit0；17/17（AIME 10，SuperGPQA canonical subset 7）
全量 native membership / 原题原gold / prompt / join /隔离直接核对
  exit0；证据各套 consumption_check.json
git diff --check
  exit0；不运行全仓测试
```

源码下载/版本为只读 HTTPS API/raw/codeload 与 `git ls-remote`；没有 stage/commit/push 或 OSS 写。早先猜测三个 OpenCompass 路径返回 404 后，改由固定 revision 的 Git tree API 找到真实 `opencompass/configs/...` 路径，未使用错误文件。原始下载后过早读取发生过一次 JSON 解码失败；生产结束后标准按文件行读取全部 26,529 成功，最终 raw 与作者仓库副本全量直接相同。失败没有改变科学范围。

`scorer_assets/` 不含 venv、全仓、原生 test gold 或现有模型预测，只含最小 reference/proposal/parser/自造合成案例。parent 可复制到独立 `scoring/<suite>_assets/`，不要把 raw/scoring 或 scorer 参考中的 gold join 模板暴露给模型 worker。待决事项最少为：后续模型与五组矩阵、预算/采样/统计；AIME 纯整数规则或其他无模型数学规则；SuperGPQA 忠实作者全文 fallback 或显式最终承诺解析。资源未定不妨碍本准备完成。
