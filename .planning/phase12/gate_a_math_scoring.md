# Gate A：MATH-500 评分合同提案与合成证据

2026-10-26；仅为 Gate A 合同提案，供 planning 冻结与 Gate B 接入，不是测试 outcome。此子任务没有读取 MATH-500 的题目、gold、solution 或任何模型预测；没有运行模型、GPU、HPC、调度或浏览器 UI。

## 建议冻结的实现

采用 **lm-eval v0.4.9.1 的 `last_boxed_only_string` + Math-Verify 0.9.0**。前者只确定回答边界，后者完成 LaTeX 提取、SymPy 表示和数学等价。不要把全文中的任意数字或中间公式当作最终答案，不增加 LLM judge 或自定义宽松字符串等价。

精确依赖：

```text
Python 3.12.14（本地合成验证；Gate B 在目标运行环境复核）
math-verify==0.9.0
latex2sympy2_extended==1.11.0
antlr4-python3-runtime==4.13.2
sympy==1.14.0
mpmath==1.3.0
```

Math-Verify 0.9.0 是 2026-01-10 的明确发行版；本次安装的元数据与导入签名已直接核对。其上游 `pyproject.toml` 将 latex2sympy2_extended 固定为 1.11.0，额外显式固定 ANTLR、SymPy、mpmath，防止环境解析时漂移。来源：[PyPI 0.9.0](https://pypi.org/project/math-verify/0.9.0/)、[上游项目配置](https://github.com/huggingface/Math-Verify/blob/main/pyproject.toml)。

final-box 函数来源：`EleutherAI/lm-evaluation-harness`，tag `v0.4.9.1`，`git ls-remote --tags` 返回 revision `d021bf846218f1bb3bdc0603864789329476d464`，文件 `lm_eval/tasks/minerva_math/utils.py`，函数位于该版本第 96–123 行。直接下载参考源码已保留在外层资产；没有导入其 datasets/few-shot/旧评分链。来源：[固定版本源码](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.1/lm_eval/tasks/minerva_math/utils.py)。

## 精确提取与比较规则

1. prompt 要求以单个 braced `\boxed{...}` 给出最终数学答案。对完整 completion 调用固定版本 `last_boxed_only_string`；取最后一个 boxed，保留其原始文本。此前中间 boxed 不作为候选。最后一个 boxed 未闭合时，不回退到更早 boxed。没有最终 boxed、裸答案或 `\fbox` 均记录提取失败并计错。这个限制来自预定输出格式，不按测试题或预测调整。
2. 仅将选出的 boxed 文本送入 Math-Verify，禁止全文额外 fallback。gold 进入独立评分过程后，只将数据集原生 `answer`（不是长 solution）包裹在 `$...$` 中解析；不把 gold 交给盲提取过程。
3. `parse` 固定 `extraction_config=[LatexExtractionConfig(try_extract_without_anchor=True, boxed_match_priority=0, normalization_config=NormalizationConfig(basic_latex=True, units=True, malformed_operators=True, nits=True, boxed="last", equations=False))]`，`fallback_mode="no_fallback"`、`extraction_mode="first_match"`、`parsing_timeout=5`、`raise_on_error=True`。这里 `try_extract_without_anchor=True` 只作用于已经隔离的最终 boxed 或 gold 的数学环境，不允许在 CoT 搜索答案。
4. `verify(gold, pred, float_rounding=6, numeric_precision=15, strict=True, allow_set_relation_comp=False, timeout_seconds=5, raise_on_error=True)`。参数顺序必须是 gold 在前；变量名保持严格，不做按位置重命名。浮点按照库的六位 rounding 与十五位数值精度比较；有理数和符号表达式保留库的数学等价逻辑。有限集合比较不依赖顺序，区间保持端点及开闭；集合、元组、scalar 不人为互换。保留该库对单位、百分数、关系式的原生规范化行为，不新增任务特判。来源：[Math-Verify grader](https://github.com/huggingface/Math-Verify/blob/main/src/math_verify/grader.py)、[项目说明](https://github.com/huggingface/Math-Verify)。
5. 每题使用独立 CPU 子进程或固定单进程 worker 的主线程；库使用 signal，不能在任意线程内启用其内置 timeout。每个题目的提取及比较包络另设 **15 秒 wall-clock 外层截止**，到期结束该 worker、保留原始输出并记录 `OUTER_TIMEOUT`。内置 parse/verify 分别 5 秒；外层截止覆盖多个阶段及转换。`TimeoutException` 继承 `BaseException`，必须显式捕获，不能仅捕获 `Exception`。不要在异常路径 stringify SymPy 对象，以免再次卡住。
6. 每条 identity 输出 `{extraction_status, verification_status, correct}`；无答案、预测 parse 失败、异常、内置/外层 timeout、返回多个不可裁决候选分别留原因，全部保留分母并计错。数学集合是一个合法数学对象，不因含多个元素而记歧义。多次中间 boxed 按最终 boxed 规则确定唯一候选。Gold parse 错误属于评分工程缺口，必须在评分合同验证中显式报错并修复，不通过删除样本、静默改 gold 或事后更换 scorer 避免。

该规则是一种明确的 final-box 自动评分协议，不声称能够识别自然语言中所有自相矛盾或意图歧义。Gate B 必须在合成/非测试材料上完成歧义状态和超时路径接入；不能根据测试 outcome 继续增加语义特判。截断但已形成完整最终 boxed 的输出按同一规则评分，另列截断状态。

## 决定性合成发现和最小验证

直接对整段 `\boxed{1} then \boxed{2}` 使用 Math-Verify 0.9.0 默认/boxed-priority 提取时，观测为一个 `{1, 2}` 的 FiniteSet；即使 normalization 的 `boxed="last"` 也会合并附近 boxed。此事发生在正常多步推理可能出现的多 boxed 输出上，可能把中间值混入最终答案，因此上述 final-box 边界是必要的可复现修正。该发现只来自自造字符串，没有测试题参与。

合成 runner 直接从固定版本 reference AST 加载 `last_boxed_only_string`，再按上述参数调用已安装库。12/12 通过：有理数/小数等价、多项式展开等价、无序有限集合、半开区间、负数、错误数值、严格变量名、没有 final-box、不完整 final-box、多个 boxed 取末项、末项损坏不救回前项、集合与 scalar 区分。验证没有人为制造昂贵符号计算；15 秒包络已在 runner 中实现，完整超时状态回归交由 Gate B 接入时完成。

资产目录（代码仓库之外）：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_math_eval_20261026/`，包含 `venv/`、`install.log`、`minerva_math_utils_v0.4.9.1_reference.py`、`synthetic_check.py`、`synthetic_results.json`。另保留了最初只读查阅的 main reference，不作为冻结实现。

关键命令与退出码：

```text
/Users/singularity/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 --version
  exit 0；Python 3.12.14
<bundled-python> -m venv <asset-root>/venv
  exit 0；只创建隔离环境，未改全局环境
<asset-root>/venv/bin/python -m pip install --disable-pip-version-check 'math-verify[antlr4_13_2]==0.9.0' 'sympy==1.14.0' 'mpmath==1.3.0'
  exit 0；完整输出位于 install.log
git ls-remote --tags https://github.com/EleutherAI/lm-evaluation-harness.git 'refs/tags/v0.4.9*'
  exit 0；v0.4.9.1 的 revision 如上
curl -fsSL https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/v0.4.9.1/lm_eval/tasks/minerva_math/utils.py -o <asset-root>/minerva_math_utils_v0.4.9.1_reference.py
  exit 0
<asset-root>/venv/bin/python <asset-root>/synthetic_check.py
  exit 0；12/12
<asset-root>/venv/bin/python -m pip freeze
  exit 0；五项精确依赖如上
```

一次非关键只读 GitHub commits API 查询返回 HTTP 403，未获得正文；后续用公开 tag 的 `git ls-remote` 和固定 raw URL 完成来源记录。浏览器 UI/CUA 均未调用。此子任务只新增本报告和授权资产目录，没有 Git stage/commit/push、平台写操作或 Gate 终态发送；由 bound executor 整合。
