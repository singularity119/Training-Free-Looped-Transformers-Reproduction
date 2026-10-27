# Gate A followup：AutoLogi 与 ZebraLogic 源产物

2026-10-27；本文件为有界子任务证据，不是 Gate terminal 或 PASS。绑定executor负责OSS/Git/终态，本子任务没有相应操作。

资产root：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/`。

## 数据已完整准备

| 主包 | 官方版本 | 实际规模 |
|---|---|---:|
| AutoLogi EN+CN | `8188zq/AutoLogi@d67fda13ab3d950403b32ca2242aee426e54472a` testing-data；对照作者HF `qzhu/AutoLogi@7ea3583898966b5588a1a379b268ec6dcbf22655` | EN1575 + CN883 =2458 |
| ZebraLogic grid_mode/test | 公共题面 `allenai/ZebraLogicBench@2f94a445d7079f20146f5443e2606049de8543e0`；作者完整评分发布 `WildEval/ZebraLogic@0a473f5a0054835754ed156d5a79c6ce27178bb1` |1000|
| ZebraLogic辅助mc_mode/test | 同上两个作者入口，单独命名空间/辅助包 |3259，不能与grid合成4259独立puzzles|

官方来源：[AutoLogi作者repo](https://github.com/8188zq/AutoLogi)、[作者HF](https://huggingface.co/datasets/qzhu/AutoLogi)、[ZebraLogic公共题面](https://huggingface.co/datasets/allenai/ZebraLogicBench)、[作者完整发布](https://huggingface.co/datasets/WildEval/ZebraLogic)。未读取模型输出或旧accuracy；文献数字不作为数据完整性证据。

`autologi/` 与 `zebralogic/` 均含 `raw/`、`inference.jsonl`、`scoring.jsonl`、`examples.jsonl`、`source_metadata.json`、`audit.json`、最小 `scorer_assets/`。辅助包完整位于 `zebralogic/auxiliary_mc/`，含独立inputs/scoring/examples/metadata/audit，不进入主包输入。

## AutoLogi 直接源事实

- 作者GitHub与HF两版所有2458行的prompt与三个verifier字段逐行直接相等；HF额外提供domain_size/solution_space_size/tags等，全部放scoring，不入prompt。GitHub每个语言文件native idx全唯一，identity=`autologi/{en|cn}/{native_idx}`；原始行序保留。
- 英文原始文件所有`lang`误写成`zh_cn`。按planning指示原值仍保留在inference的`lang`，`language`/`normalized_language`分别依据官方EN/CN文件名给出en/zh，metadata解释来源。没有覆盖原始值。
- EN206个原生group_id、CN139个；这是当前发布文件实数，不把论文源语料210/147误说成当前完整测试数，也不从中挑base或difficulty子集。
- 所有原生prompt精确保留；它们已包含每题合法输入格式例子，作者明确注明“不一定是正确方案”。这些不是额外solved few-shot，故examples记录2458条原生格式例并标`already_in_user_message=true`；不得再次拼接或当gold。主包无额外few-shot。
- `code`三个字段（Inputs_Check/Constraint_List/Traverse）只进入独立scoring文件。2458条verifier字段静态AST语法检查零错误，**没有执行任何原生verifier**，不声称独立证明了每题可解或枚举了合法解。
- 官方评分接受任意通过inputs_check与全部constraint_list的安排方案，不是对固定gold文本exact match。存在多个合法解时无需猜某一参考解。
- 精确/NFKC+空白题面重复均0组；2458个身份与scoring完整且同序。
- 作者HF数据card明确Apache-2.0；GitHub根未提供可见独立LICENSE，不能自动把数据card许可代入整个代码仓库。

## ZebraLogic 直接源事实

- `allenai` grid1000的solution全部是`___`占位；mc3259不含answer。作者`WildEval`当次API `gated=false`，匿名公开下载grid1000完整solutions和mc3259完整answers，没有申请、访问绕过或隐藏endpoint。
- 主grid公共与gold数据逐条id/puzzle相等、header/行列shape一致；完整gold无空/`___`cells。作者顶层legacy1000与grid_mode1000逐记录直接相等，是别名，不新增1000题。
- 25个网格size从2*2至6*6，每个40题；完整1000全部保留，没有只选easy/hard。exact/NFKC+空白重复0组，native id全唯一。
- 主prompt直接沿作者 `WildEval/ZeroEval@8c1485edf12c6efb5f69135a562927c5ad484059` 的 `src/templates/ZEBRA_GRID.py` 与 `apply_lgp_grid_template`。包含一个作者3-house/2-attribute solved demo；其题面与全部1000题直接exact/NFKC+空白比较均0重叠。
- Prompt输出shape只从公共占位grid取得header及house数量；未从gold solution值渲染。输入不含实际当前题solution字段。
- 辅助mc3259的原生answer是选项**文字**，不是字母；全部3259的原生target均唯一精确匹配一条原生choice。提案blind JSON answer给合法字母→完整题面choice identity；独立评分时原生text target从同一choice数组映射相同identity，不能裸letter与native text比较。完整源文字保留，不改target。辅助generic MCQA prompt不是作者canonical zebra-grid路径，不自行升级为主任务。
- 两个数据card/API都没有license字段；不能借第三方目录推断Apache。ZeroEval scorer代码的独立LICENSE为Apache-2.0。
- 原Qwen3报告的81.0/35.2是否与当前固定来源、模板、单次/多次协议完全相同未确认；4B原版也不是2507，不把此来源参考当复现合同。

## 评分规格与最低合成检查

AutoLogi reference：固定作者 `evaluation/eval.py` 与 `evaluation/run_code.py`。提取顺序为末个fenced block，否则末个完整dict，否则末个list；沿作者literal_eval/赋值右侧/JSON fallback。CPU4项测试包含list/dict/assignment/无答案及不可执行表达式拒绝。原生program scorer20秒；后续必须在无网络、无凭据、只读根、新鲜逐题工作目录的隔离runtime执行，建议外层25秒、CPU1/1GiB；作者裸subprocess本身不构成足够sandbox。本Gate不为sandbox未具备而停止数据准备，也未在宿主运行未知代码。

Zebra reference：固定ZeroEval `extract_last_complete_json`，输出`solution`按House N/原生列名连接。作者cell值`lower().strip()`，list-valued cell按作者取第一项；主指标全部cells正确的puzzle accuracy，附cell accuracy。只准备single-output规格，不继承作者best-of-n用gold选最好输出。纯自造2-house/1-attribute合成完整正确与部分错误测试通过；没有对正式题预测运行scorer。

`scorer_assets/`仅放小型官方prompt/scorer源码、版本/run_spec与合成示例，不含venv/日志/全repo；source metadata不含具体gold或verifier程序。Auto解析adapter与ZebraJSON/cell逻辑使用stdlib，固定测试Python3.12.14；源parquet预处理隔离venv `pyarrow==23.0.1`。Auto作者完整CLI wrapper的进度依赖建议`tqdm==4.67.1`（发行版本存在性已从PyPI直接核实），不是本Gate实际执行原生评分的证明。

## 代码与命令

新增（未Git stage/commit）：

- `src/tflt/loopscope/phase12_followup_logic.py`
- `scripts/loopscope/phase12_followup_logic_prepare.py`
- `tests/test_phase12_followup_logic.py`
- 本报告

核心命令和exit：

```text
git ls-remote https://github.com/8188zq/AutoLogi.git HEAD -> exit0，上述固定revision
git ls-remote https://github.com/WildEval/ZeroEval.git HEAD -> exit0，上述固定revision
<asset>/zebralogic/venv/bin/python -m pip install pyarrow==23.0.1 -> exit0，仅隔离venv
PYTHONPATH=src <asset>/zebralogic/venv/bin/python scripts/loopscope/phase12_followup_logic_prepare.py --root <asset> -> exit0
PYTHONPATH=src python3 scripts/loopscope/phase12_followup_logic_prepare.py --help -> exit0
PYTHONPATH=src python3 -m unittest discover -s tests -p test_phase12_followup_logic.py -v -> 4项exit0
```

公开下载URL、落盘文件与字节在各套 `acquisition.json`；公开原始parquet及作者code均保留。一次尝试完整ZeroEval codeload因大仓库下载拖长由本子任务主动Ctrl-C终止exit130，未解包/读模型outcome；随后只取固定raw源码文件完成目标。几个猜测的非实际源码路径404，已用README `_TEMPLATES.py` / task_configs定位真实路径；没有以404替代缺失数据。

源产物已准备；Auto原生verifier隔离执行、aux MC完整评分adapter、未来模型/panel/budget/sampling/统计仍未授权/未运行。无HPC/SSH/VPN/browser/CUA/GPU/调度/权重/凭据输出/摘要值；没有修改当前C路径或旧资产，没有OSS写、Git整合或向planning发送terminal。
