# Gate A followup：LiveCodeBench v5 完整数据及评分准备

2026-10-27；本文件为有界准备证据，父 executor 负责整合、OSS发布、Git与终态。没有推理或代码执行授权。

## 已准备的主包

本轮按 extension handoff 末段的 planning 决定，采用官方 HF `v5` config 对应的 `test5.jsonl` 完整167题，保留全部源行。不是累计 `release_v5` 的880题，也不是v6/latest。严格日期窗164仅保存membership参考，不替代主包，不授权另跑。

主包根：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/livecodebench/`。

| 文件 | 行数/内容 | 字节 |
|---|---|---:|
| raw/test5.jsonl | 完整官方原始167行；包含隔离评分测试，不能发给推理worker | 557699297 |
| inference.jsonl | 167；gold-free、原题/原starter、精确通用chat prompt提案、稳定identity | 741596 |
| scoring.jsonl | 167；public tests + 原样opaque private payload + func_name等评分metadata | 557472243 |
| examples.jsonl | 167；各题公开sample tests，共441个cases；不是跨题fewshot | 114754 |
| source_metadata.json | 版本/配置/167完整identity、日期/计数/协议；无隐藏测试或gold值 | 20569 |
| audit.json | 直接回读、字段隔离、重复/重叠和静态验证 | 3692 |
| strict_date_membership_reference.json | `[2024-10-01,2025-02-01)`内164 identities，仅参考 | 6686 |
| scorer_assets/ | 下述12个最小参考文件；只发布到独立scoring资产prefix | — |

语言为英文题面、候选语言Python。167题中AtCoder105、LeetCode62；stdin105、functional62。稳定identity为 `livecodebench_v5:{platform}/{question_id}`；source_id保留platform/question_id，另保留原question_id、contest_id、source_index、原生顺序，167 identities唯一。

没有模型输出、已有预测、correctness或正式成绩进入这些文件。所有私有测试只在scoring及原始raw，未进入inference、examples或source_metadata。公开样例本来属于同题题面，保留不构成跨题fewshot。

## 官方版本、日期与报告边界

HF仓库：`livecodebench/code_generation_lite`，固定revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`。原始loader及README的固定版本副本在 `raw/hf_pinned/`。

- [固定loader](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/code_generation_lite.py) 的 `ALLOWED_FILES['v5']=['test5.jsonl']`。
- `release_v5`累计test1..test5；官方README称May2023–Jan2025共880。`v4_v5`是test4+test5，并不是“Oct后”的同义词。
- [固定test5](https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test5.jsonl) 实读167行，实际date最小2024-09-22T00:00:00、最大2025-01-04T18:30:00。没有2025年2月记录。
- 全部成员、原date及原序存于source_metadata；没有静默按日期筛样。

三条早于2024-10-01的源记录全部保留：

| 原始行号（0-based） | source_id | contest_date |
|---:|---|---|
| 84 | atcoder/arc184_d | 2024-09-22T00:00:00 |
| 85 | atcoder/arc184_c | 2024-09-22T00:00:00 |
| 86 | atcoder/arc184_e | 2024-09-22T00:00:00 |

`REPORT_MEMBERSHIP_NOT_CONFIRMED`：该官方v5成员与Qwen报告“2024.10–2025.02”描述不完全相符，不能声称与报告54.2/21.3精确同集。后续正式实验需另冻结“官方v5版本评测”或“报告精确复现”目标；本轮准备167的决定已由planning作出，不阻碍数据交付。

许可证如实保留差异：HF README YAML仅写 `license: cc`，没有具体CC版本；HF loader `_info`写MIT License；官方runner仓库LICENSE为MIT（已附）。没有把三者擅自合并成确定的数据授权版本。

## Prompt与示例

官方runner固定revision `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`，源码来自 [官方仓库](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24)。原文件在raw/official_repo；仅静态读取，没有import或运行。

提案为作者 `get_generic_question_template_answer` 加 `SYSTEM_MESSAGE_GENERIC` 的0-shot chat路径；逐题system_message/user_message已完整物化。正文是原question_content，functional题保留原starter_code；stdin题要求读取stdin/写stdout；答案按官方要求放在Python fence。没有额外CoT文本、测试gold或私有tests加入prompt，也没有加载tokenizer或替未来模型渲染chat template。

官方通用system message及两种格式常量经AST读取后与本地准备器直接比较3/3一致；没有执行来源代码。作者base-model fewshot参考文件func.json/stdin.json各2例已保存在raw，未插入本chat提案。四例与全部167题面逐一精确和NFKC+空白规范化比较，无重叠；全量题面精确重复0组、规范化重复0组。原分母保持。

后续模型、chat template、采样数、token预算、是否使用该通用prompt及正式统计仍待合同冻结。本轮未继承当前C的8192/greedy/五组面板作为新bench科学授权。

## Scorer资产与隔离执行规格

`scorer_assets/`不含完整仓库、venv、其他release、模型依赖或真实模型输出：

- 三个精确官方源码文件：`lcb_runner/evaluation/testing_util.py`、`compute_code_generation_metrics.py`、`pass_k_utils.py`，加两个空package init。
- 官方MIT LICENSE。
- 精确prompt常量/函数、`extract_code`、problem/payload处理的参考摘录文本（仅参考，不作为宿主可执行入口）。
- `requirements-scorer.txt`：numpy2.2.5、tqdm4.67.1，来自同revision官方uv.lock的锁版本。官方poetry.lock版本不同；本提案明确选uv锁，不将两套版本混用。读取预制JSONL的scorer不需torch/vllm/API SDK/HF datasets；Python3.11.x的精确patch和实际镜像仍待下门验证冻结。
- `runtime_spec.json`：精确提取、比较、错误、timeout与隔离要求。
- `synthetic_public_fixtures.json`：本agent手写stdin/functional各一题；只做静态提取验证，未运行候选代码。

官方提取器通用chat分支取最后两行含三反引号之间的文本，不足两个fence则空。没有修复、任意搜索可执行片段或LLM judge。评分样本的test顺序为public后private，fn_name来自metadata.func_name。

全部167 private_test_cases均是非空编码字符串；原文直接回读一致。按parent要求保持opaque，宿主未进行base64/zlib/pickle解码；official loader的pickle路径只作为未来隔离环境内的解码参考。因未解码，未宣称私有测试总case数已核实。

作者默认compile及每case timeout=6秒，外层candidate进程join为 `(timeout+1)*N_tests+5`，即 `7*N_tests+5` 秒。functional对JSON参数/目标进行调用，tuple预测转list后精确Python相等；stdin比较剥离首尾空白后的逐行文本，或逐token Decimal精确相等，没有额外无序集合或近似浮点宽容。candidate只有全部case结果>0才pass；多采样pass@k与单次生成不能互换。

错误保留分母：无合法代码/解析失败、compile/syntax、WA、timeout、runtime、runner、sandbox限制及缺失记录。官方错误码WA=-2/TLE=-3/runtime=-4/runner=-5；外层global timeout可返回-1。`check_correctness`的无result分支可能随后触发metadata访问异常，未来隔离adapter须保留真实runner错误并按失败处理，不能当缺题删除。

隔离规格为提案，未实测：每candidate独立非特权sandbox、无网络、只读runtime/scorer及单题评分输入、有限tmpfs、不挂用户home/凭据/模型/其他项目；建议CPU1、内存4GiB、pids64、tmpfs256MiB及上述有界外层wall timeout，具体镜像/限制仍待正式评分Gate准入。官方reliability_guard自身明确不是安全sandbox，且run_test调用它时未传maximum_memory_bytes；不能把其“4GB”注释当实际内存上限。宿主不执行未知代码是本handoff的明确边界，本轮未启动容器或代码执行。

## 验证与命令

新增准备器：`src/tflt/loopscope/phase12_followup_livecodebench.py`，只用Python标准库，无torch/transformers/datasets导入，不执行题目代码/官方代码，不解码private payload。

```bash
PYTHONPATH=src python3 -m tflt.loopscope.phase12_followup_livecodebench --root /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/livecodebench
PYTHONPATH=src python3 -m tflt.loopscope.phase12_followup_livecodebench --help
```

两者退出0。第一次在preparation membership决定前生成同一完整167，之后仅将pending状态更新为planning选定完整167，成员/原序/题面/私有payload均未变化。准备器当前源代码反映已决定167；不会覆盖已有派生文件。来源下载使用urllib HTTPS固定官方URL，test5总557699297字节，原文件完整保留。

工程验证：全量167 ID/原序在inference与scoring直接回读闭合；167 private payload与原始字段逐条直接相等；七个手写文本/渲染/规范化case通过；两种公开合成fixture提取2/2；prompt常量3/3；三个官方scorer文件仅AST语法解析3/3，无import。检查事实在audit.json。

区分状态：**数据已准备、提取与schema静态验证通过；官方代码评分/隔离runtime尚未运行验证**。没有以静态验证冒称execution pass@1闭合。

## 未做及父executor下一步

没有browser/CUA、HPC/SSH/VPN、GPU/模型、调度、权重下载、凭据读写、内容摘要、Git、OSS写入、Gate终态或再委派。没有改动当前C runtime/scorer/launcher、旧资产或planning-owned控制文件。

父executor可直接按identity核主包，并将inference/examples/source_metadata与独立scoring/scorer_assets分离发布及回读。raw全部含私有测试，应只留原始资产存储或评分侧，不能镜像到推理prefix。后续最少科学决定为模型/采样预算/正式prompt和统计目标；评分执行Gate另需固定隔离镜像/依赖并在隔离环境验证合成样例。
