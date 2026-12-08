# Phase 13 Gate A evidence — AUDIT_REQUESTED

2026-11-02；executor `01a19b77-2ba4-7223-9dd0-3d63cbcdb751`；planning `01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。
本包是本地工程核验与冻结建议，不是 Gate PASS、正式 runtime 或实验结果。正式派发后读取 control/plan/handoff；资源补充后重读 control。skill 与 references/protocol.md 已实际读取。

## 1. Repository / changes

- Repo `/Users/singularity/Desktop/tflt_digai/tflt`，branch `loopscope`，起止 revision `eedccbc92a4a4836909b7117c67828494cb52b5a`；基础祖先检查 exit 0。
- 已有 tracked dirty：`.planning/README.md`、`.planning/phase11/loopscope_phase11_control.md`、`src/tflt/__init__.py`、`src/tflt/loopscope/phase12_followup_scoring.py`、`src/tflt/loopscope/phase12_followup_scoring_knowledge.py`。完整状态路径列表见 `git_state.json`（153条，含既有 untracked 与 phase13 目录）。未改动这些文件。
- 本线程新增仅本目录 `operator_check.py`、`select_panel.py`、`panel.jsonl`、`selection_summary.json`、`git_state.json`、本证据文件及终态交付记录；人类摘要在外层 `资产/报告/phase13/gate_a/REPORT.md`。
- 未修改 control/plan/handoff、旧代码、历史工件；无 commit/push、模型推理、GPU、SSH/VPN、云/调度访问、下载或环境安装。
- 两个窄只读 subagent 分别定位数据/parser与旧C2/Phase9证据；主executor直接复读决定性代码，自己生成身份、执行CPU核验与整合交付。没有委派写入/Git/远程/terminal权限。

## 2. C2直接来源表

| 项目 | 核查结果 | owning source（repo-relative） |
|---|---|---|
| 模型 | Qwen/Qwen3-4B-Instruct-2507；BF16，batch1；实际 model/tokenizer revision均 `UNVERIFIED_OSS_COPY` | `src/tflt/loopscope/phase12_pipeline.py:30`；`scripts/loopscope/phase12_worker.py:96` |
| 实际目录/架构 | `/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507`；36层、hidden2560、context262144；transformers4.51.3，EOS151645/151643、pad151643 | `.planning/phase12/gate_c_final_evidence_20261027/cloud_metadata.json`；`phase12_worker.py:103` |
| 窗口 | zero-based inclusive `[15,18]`，实际第16–19层，残差边界B15→B19 | `src/tflt/wrapper.py:63`（end+1）；`phase12_worker.py:128` |
| Euler | K2，alpha1，beta0，h=alpha/K=0.5；delta=B(x)-x，先transform(delta,t)，后x+h*delta | `src/tflt/strategies.py:59`；`scripts/loopscope/run_phase11_accuracy.py:118` |
| cache/decode | block、cache first、decode full；每层每forward K+1次原始调用含一次cache stash，科学迭代仍K次 | `phase12_pipeline.py:30`；`phase12_worker.py:142` |
| valid rows | attention有效且排除 tokenizer special IDs/pad IDs；目标是这些行的最后一个，不能简称最后一个attention=1行 | `src/tflt/loopscope/phase11_adapter.py:25` |
| current_t | prefill t0/t1各拟合本组当前未干预残差，立即作用本轮目标行；decode按t复用本题bank；逐题reset，无decode SVD | `src/tflt/loopscope/phase11_runtime.py:13`、`:51`、`:123`、`:151` |
| SVD | 模型原dtype先切有效行，再FP32，未中心化/未行归一化，reduced SVD；旧CUDA指定gesvd | `src/tflt/loopscope/phase9_runtime.py:36` |
| 零矩阵 | 旧C2拟合零能量会报错；Phase13 A/B零矩阵恒等是新算子合同，不能冒称旧C2已有 | `phase9_runtime.py:67` |

**建议冻结**上述实际索引/有效行/步长/bank语义；A与B及B-MN都在其各自轨迹拟合。B-MN在自身当前delta计算B反事实范数，绝不借B组真实轨迹范数。B/ B-MN的方向及系数在prefill按t冻结，decode复用；只改目标行并cast回原dtype。新模型来源需以实际指定目录与配置核对；不得把 `phase11_data.py` 的历史HF revision常量代替云复制来源。CPU数学核验不证明CUDA gesvd、BF16回写或真实缓存路径。

## 3. 数据、prompt、预算和身份

完整640行身份：`panel.jsonl`；来源/抽样摘要：`selection_summary.json`；可复现只读选择脚本：`select_panel.py`。
状态为 `PROPOSED_FOR_PLANNING_FREEZE`：由规划批准后冻结，不由A自封科学合同。Numpy2.5.4，单一PCG64(20261102)连续流，按下表顺序无放回抽取，选后按源行排序，不去重原生内容。plan没有显式规定重置RNG还是连续流，本包提交“连续流+固定stratum顺序”供裁决；不根据结果选种子。

| stratum（抽样顺序） | 源N | 选中N | detailed N |
|---|---:|---:|---:|
| GPQA Main |448|128|8|
| LogiQA2 test |1572|256|8|
| logical_deduction_five_objects |250|64|8|
| tracking_shuffled_objects_five_objects |250|64|8|
| boolean_expressions |250|64|8|
| date_understanding |250|64|8|
| 合计 | |640|48|

- GPQA：`idavidrein/gpqa@56686c06f5e19865c153de0fdb11be3890014df7`，`dataset/gpqa_main.csv`，Main448/main_csv，非Diamond。直接本地来源绑定为外层 `资产/报告/phase11/gate-d11-instruct2507-20261022/alignment.json`。
- GPQA身份来自外层 `资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-raw/worker-*/native/complete/*.json` 的 `record.identity/canonical_index`：448唯一identity，index完整0..447。选样只用identity/index/task，不使用generated text、预测、correctness或gold。文件含历史输出，但脚本不访问这些字段。
- GPQA实际输入未在本地找到。精确待后续授权回读目标：`/jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/instruct-pool.json`（D11 `closure.json`）。当前只闭合身份，不能声称已具可执行GPQA输入，不从输出反推题面，不换源补缺。
- GPQA prompt：0-shot CoT，`phase11_data.py:31,113` 的 `Final answer: (X)` instruction；既有选项shuffle seed20261008、按原始全448源顺序构造（`:173`起）。后续恢复pool后先按完整源构造选项，再按身份取128，不能在子集上重新shuffle。原生单user chat，add_generation_prompt=True，no thinking markers，见 `phase11_instruct2507.py:43`。
- GPQA预算直接检查448 native记录：全部max_new_tokens=8192，prefill token89–2819；历史 `phase11_instruct2507.py:11` 的8192/262144才是Instruct覆盖值，不能误用通用 `phase11_data.py` 的2048常量。
- LogiQA输入：外层 `资产/数据/phase12/gate_a_20261026T0910Z/package/inference/logiqa2.jsonl`；1572行、source_index0..1571；identity保留原id加row后缀，原生id可能重复。作者 `csitfun/LogiQA2.0@955e1d3df6c59d9bfb44d9913da1e1a27ec14e18`，`logiqa/DATA/LOGIQA/test.txt`。
- BBH输入：同目录`bbh.jsonl`，总6511行，四指定任务各250；`suzgunmirac/BIG-Bench-Hard@9ee07bd481feebf959a6b59d61ea57bdcf30964d`，每任务原生`bbh/*.json`及作者`cot-prompts/*.txt`。来源绑定见 `.planning/phase12/loopscope_phase12_contract_v1.md:9`。
- LogiQA 0-shot CoT、`Answer: (X)`；BBH每任务作者3-shot CoT与原始答案域；完整user_message及answer_spec在无gold输入中。构造入口`phase12_data.py:166`，原生chat renderer `phase12_pipeline.py:90`；不修改prompt。
- 六组同预算8192；3840次生成，token上限31,457,280另加prompt/SVD；这不是GPU-hours预测。GPQA已有完整8192运行证据，LogiQA/BBH已有同预算路径；新pool tokenization/context闭合仍属后续真实预检。

## 4. 确定性parser建议与复用判断（请求规划裁决）

| 基准 | 建议统一六组入口 | 确定行为 |
|---|---|---|
| GPQA | `src/tflt/loopscope/phase11_s2.py:10` `extract_s2(text)`；D11名 `D4-whole-output-GPQA-S2-v1` | whole output完整Final answer行；沿`phase11_posthoc.py:6`正则；大小写无关，匹配行规范化后仅一个不同A–D才接受；冲突/无匹配失败 |
| LogiQA | `src/tflt/loopscope/phase12_scoring.py:74` `extract(row,raw)` v1 | 严格独立 `Answer: (X)`；不同明确答案冲突保留失败 |
| BBH | 同一v1入口 | 显式Final answer/Answer/So the answer is，按公开answer_spec规范化；不含gold或语义裁决 |

这保持同任务六组一致，但v1不等于历史Phase12 v2结果口径，不能将新旧准确率当完全同口径。`scripts/loopscope/phase12_v2_extract.py:101` auto只是安全格式子集，未决返回None，`:158`还把修正/冲突送语义复核；不能将其当作全自动覆盖，也不复用历史个案裁决。若规划选择v2并把None统一解析失败，那是另一需明确批准的新口径。

**建议fresh六组，不复用历史结果作为新实验cell。** 旧GPQA D11只有Native/C2/F3，缺普通Loop；虽身份/预算可定位，模型copy revision与目标输入尚未重闭合。LogiQA/BBH历史五组和新选中题可对应，但历史v2人工语义口径、源代码/模型实例与新增诊断不同。可保留历史输出作背景，不默认得到复用许可。解析失败保留科学分母；基础设施无效单列缺失，不计错误零分。

## 5. 算子CPU核验与理论界限

`operator_check.py`是数学示例，不是Gate B runtime。NumPy FP32 reduced SVD；阈值以s1缩放后float64累计求和，再生成FP32系数，使用全部奇异值，不截top-r。
容差：`rtol=32*eps32`，`atol=32*eps32*scale`，阈值方程残差界为`32*eps32*sum(s)`（极小正数保护只用于数值容差，不改变科学lambda）。测试尺度1e-8/1/1e8；A近重根gap为0/1e-6/1e-3，无额外调参阈值。

8组检查全部通过（exit0）：零矩阵/零target；(10,9,1)阈值19/3、active rank2及尾1保持；尺度阈值方程；A近重根连续趋零；rank1 A=B=lambda0.5/gamma0恒等/阈值相等系数零；B-MN同callback范数与方向；局部/全矩阵区别；非有限输入拒绝。

具体反例：R=diag(10,9,1)，全矩阵B后谱=(19/3,19/3,1)，只改第0行后谱=(9,19/3,1)，首方向改变；全矩阵目标值30.33333323，局部47.22222339。因此不能把局部操作宣称整矩阵近端最优或实际谱不换序。B-MN仅匹配自身当前delta的B反事实输出范数，保持delta方向；不匹配跨生成轨迹。

[ReSN v6 §3–5](https://arxiv.org/html/2404.12008v6) 已读：它分析推荐打分矩阵的流行度与主谱，并在推荐训练损失加谱范数平方正则；加速使用与列和/流行度关联的近似；实验是推荐数据集、NDCG与公平性。它没有验证LLM局部残差推理收益，也不提供本算子的防换序保证。不得移植其列和近似来替代本阶段SVD。

独立数学说明：整矩阵目标`0.5||Z-R||F²+gamma/2||Z||2²`按奇异值缩减到min(si,tau)，一阶条件`gamma*tau=sum(max(si-tau,0))`；这是标准谱近端结构。单重top1时，`0.5||R||2²`梯度为`s1*u1*v1^T=R*v1*v1^T`，梯度一步正是rank1比例缩减。近重根下方向不唯一，且实际仅一行更新，所以不能包装为原创理论保证。零矩阵/零残差/不适定方向应单列诊断，不填虚假cos值。

## 6. Phase9历史证据与新诊断

`phase9_spectral_core.py:56`已实现本组当前状态的rank1 matched-norm；`phase9_gate_e_runtime.py:185`已有lag1，t>=1用前一轮方向，当前拟合给下一轮；与current_t在t0即干预不同。不能声称本阶段首创matched norm或lag1。

本地外层资产中包含phase9的工件文件数为0；未找到原始`diagnostics.json`/score文件，不能本次复算历史采集覆盖。历史 `.planning/phase9/loopscope_phase9_gate_b_acceptance.md:7`记载四个完整512诊断（4B13:16 K2/K3、1.7B12:15 K2/K3），2048 cell-records；其余五debug cell缺失获准不补。此数是历史验收记载，不是本次原始工件计数；字段存在不等于全九组采集完成。Gate E acceptance的lag1运行/结果亦仅作历史验收证据，不冒称本次raw重验。HPC禁访，未为补历史证据访问远端。

新面板每stratum选中源序前8，共48题（panel布尔字段）。建议六组均保留相同identity标记；干预组prefill t0/t1记录实际目标行改前/后谱、|cos|、头部子空间主角，未干预组作可适用参照；无loop的Native没有loop t，标N/A而非伪造。全640记录s1/s2/gap/头能量、B rank/tau（适用组）、投影能量、更新量、前后范数、tokens、截断/解析失败、耗时；W→R/R→W到封存后评分才生成。decode只保存有界标量汇总，不持久化全部向量。主角比较的秩/退化边界由B明确记录，重根处不将任意basis旋转或符号翻转当不稳定。

## 7. 资源与成本

用户资源补充已由planning写入control：灵境仅A100/H20；小卡池可省略quota_project直接单卡；保障组名称按前缀 `a100_agi_large*` / `h20_agi_large*` 匹配（包括`a100_agi_large_16`等后缀），按实时预扣余量选择；允许申请多卡实际单卡预检，分别记录申请/实际。用户“当前A100小卡池9张”不是本线程核验或未来保证。A仍不访问云/提交；后续exact handoff负责实时准入及提交。平台/quota不再作为整体缺授权的阻塞。

直接旧表 `.planning/phase12/gate_c_final_evidence_20261027/cell_health.csv`：

| benchmark | Native秒/题 | LoopK2秒/题 | C2秒/题 | C2平均生成tokens |
|---|---:|---:|---:|---:|
| LogiQA2全1572 |27.205|31.383|32.881|857.112|
| BBH全27任务6511 |20.419|24.453|28.510|559.561|

旧运行A10080GB及packing上下文，非新面板四BBH、GPQA或新B的直接估计。旧C2 attempt elapsed24286.066秒/16申请卡含旧新复用，并非完整新实验总GPUh。**Phase13 GPU-hours未知**；Gate C需代表性prefill SVD、decode tokens/s、生成长度、单worker峰值与packing吞吐；避免由进程耗时简单相加成卡时。建议优先小池单卡<30分钟预检，完成同关键路径后再选正常授权资源与安全有界packing；不固定从旧实验搬16卡或由显存字段猜最大并发。

## 8. 命令、退出码与已知修复

全部在repo根执行；只读`cat/sed/rg`用于上述直接文件。精确关键执行：

```sh
git status --short --branch
git rev-parse --show-toplevel
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD
git merge-base --is-ancestor 4f59bd93eca4da3cbf458a93508f91c5b23912bc HEAD
python3 -c 'import numpy; print(numpy.__version__)'
PYTHONDONTWRITEBYTECODE=1 '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' -c 'import numpy,sys; print(sys.executable, numpy.__version__)'
PYTHONDONTWRITEBYTECODE=1 '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' .planning/phase13/gate_a/operator_check.py
PYTHONDONTWRITEBYTECODE=1 '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' .planning/phase13/gate_a/select_panel.py
```

Git各项exit0。默认python3 NumPy缺失exit1，改用既有只读venv探测exit0（NumPy2.5.4），未安装依赖。operator_check首次exit0，8组通过。select_panel首次因repo parents[4]错误定位导致N=0 assertion exit1；改parents[3]后telemetry误置record下KeyError exit1；检查真实schema后改为top-level telemetry，第三次exit0，640/48/448闭合；这两次失败没有产生panel文件或改变抽样科学。panel/summary通过apply_patch保存stdout结果，所有项目文本写入均apply_patch。

探索时几次不存在猜测文件（如`phase12_scoring_v2.py`、`run_phase12_generation.py`）的rg exit2，环境glob无匹配；均改用上表真实入口。未跑历史测试、全套测试或模型。不声称CPU数学覆盖真实GPU路径。

保存后只读检查exit0：panel回读为640唯一身份、48诊断、六strata计数与summary一致。`git diff --check -- .planning/phase13/gate_a` exit0（新文件未tracked，此命令不代替内容检查）；final tracked dirty列表与起始相同，revision不变。

## 9. 请求规划裁决

1. 接受实际C2索引、步长、valid-row与bank语义；保留模型copy来源未核验限制，fresh六组，不声称旧C2零能量恒等。
2. 冻结本包640/48身份与单流PCG64细化；接受GPQA Main448和8192预算；后续获授权恢复exact gold-free pool再闭合prompt/选项，不能换源。
3. 决定GPQA S2 + LogiQA/BBH v1为六组统一确定性parser，或另行明确v2无语义回退口径。保留Phase9 raw不在本地的证据限制；不以此扩展历史审计。

本Gate可提供B最小实现依据；是否接受以上待冻结事项及B准入由planning决定。A无下一Gate权限，不自行PASS。
