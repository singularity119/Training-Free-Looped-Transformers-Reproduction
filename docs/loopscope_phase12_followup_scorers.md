# Phase12 五新基准评分器 v1

## 2026-10-28 灵境 CPU 执行验证支线

用户已授权现在由原 Gate B 提交灵境 CPU 验证；覆盖下文历史的本机-only/延后云提交边界。无需本机 Docker。可信探针 job4421298/page4989735 已完成：零GPU，Linux x86_64，平台Python3.12.13，mount/PID/network/user namespace创建成功，cgroup为v1；后续真实验证已由下列v4任务完成。

旁路 `phase12_followup_scoring_namespace.py::NamespaceSandbox` 使用逐题独立 namespace 与真实 cgroup-v1 cpu/memory/pids 子组，仅绑定固定Python、最小适配器、LCB作者源码；空只读根、65534、禁网、清空环境、有限tmpfs、CPU1、Auto1GiB/LCB4GiB、pids64及原wall限制。真实可信探针须先通过；marker只防误调用，不充当隔离证据。超时以可信派生子进程检验清理，子组为空后删除。未通过则不运行verifier/candidate/private decoder。

远端入口 `phase12_followup_cpu_start.py` 在任务专属临时目录部署离线依赖；驱动 `phase12_followup_cpu_validate.py` 按顺序要求实际隔离通过、15合成分支与13真实执行全部符合预期、167条private完整case/schema通过。逐条结果、实际资源、退出码及失败证据写fresh run。部署Python固定为Astral python-build-standalone的3.12.14+20260814及3.11.14+20251014，LCB离线依赖numpy2.2.5/tqdm4.67.1。没有修改评分语义、模型预测或正式推理授权。

本模块仅接入 AutoLogi / AIME2025 / ZebraLogic grid / LiveCodeBench v5 / SuperGPQA。原三基准 Gate D 的 scorer、数值 core、数据与结果不在此模块内。没有生成模型预测或新增正式推理授权。规则依据本次 Gate B handoff 与用户选择；后续推理合同由planning/C独立冻结；本B不修改该合同，也不从scorer默认推断重复次数。

## 已验证与待验证

已在 CPython3.12.14、纯标准库环境执行解析/纯评分/两阶段CLI合成测试；完整30184主identity、输入与评分文件同序、评分JSON/schema和可见答案域可加载。Super必须使用已发布五例CoT overlay；此代码不改prompt。

本机未发现 Docker/Podman/Colima/Lima/nerdctl/Apple container CLI，也没有已检查的本地Docker socket或Docker/OrbStack/Podman Desktop应用。早期本机 `sandbox-check` 退出3的证据保留。AutoLogi/LCB真实隔离执行及167条private审核现已在灵境Linux namespace后端完成；本机Docker仍不可用，下列Docker镜像和后端仍未实测。不能把静态源码检查、marker、普通subprocess或作者reliability_guard称为sandbox通过。macOS存在sandbox-exec，但本次没有把未验证的Seatbelt配置当成满足本合同的现成容器runtime。

## 冻结评分语义

| 任务 | 盲提取与评分 | 超时/环境 |
|---|---|---|
| AutoLogi | 作者末fence→末完整dict→末list，literal/赋值右侧/JSON fallback；保留tuple等Python literal类型。仅在隔离内运行原生inputs_check与全部constraint_list，任意合法解可得分，不跑Traverse、不做字符串EM | 纯解析5秒；原生20秒；外层25秒；Python3.12.14，1CPU/1GiB/pids64/tmpfs256MiB；真实执行已在灵境namespace后端验证 |
| AIME2025 | 最后完整braced boxed及明确Answer/Final Answer承诺须一致；0..999十进制整数，前导零等价。可剥显示括号/LaTeX包装及一个句点，拒绝符号、分数、小数、多答案、裸CoT数字和损坏末box；早期boxed视为中间值 | 子进程wall5秒；没有MathVerify/LLM judge。每未来组固定30×64=1920，均值accuracy=correct/1920，非pass@64/投票 |
| Zebra grid | 作者最后完整JSON，`solution`按House1..N与原生列名对齐；lower/strip，list-cell只取第一个值；完整网格accuracy主、cell accuracy辅助；坏JSON/缺格留完整分母 | 盲JSON解析wall5秒；源target shape错误显式工程失败；不按gold挑best-of-n |
| LCB v5 | 固定作者最后两个含三反引号行之间的Python代码；public后private，stdin/functional沿作者runner；所有case结果>0才pass。私有JSON/base64+zlib+pickle只可在隔离内解码 | Python3.11.14/numpy2.2.5/tqdm4.67.1；compile/case6秒，作者join7×Ntests+5，容器外另有10秒启动包络；1CPU/4GiB/pids64/tmpfs256MiB；真实执行已在灵境namespace后端验证 |
| SuperGPQA | 主口径只收明确Answer/最终answer-is/最后boxed/独立末行标签，按本题4–10选项映射合法标签或唯一规范文字，不搜推理任意字母，冲突拒绝。与忠实作者five-shot parser分别盲提取、一起封存、独立gold比较 | 主wall5秒；作者每regex5秒，最多24次搜索的外层125秒；作者原pattern优先级、首个Question:截断后重试全文、globalA–J、捕获小写不自动大写及原文字匹配行为全部保留 |

Super主文字规范：HTML unescape、NFKC、空白折叠、casefold、单末句点；原生括号文字先精确规范匹配，再剥显示包装。作者对照的两段scalar函数与固定作者源码AST一致，未执行来源模块的顶层imports/main。主与对照差异逐条记录原因，禁止见新正式outcome后切换规则。

来源固定：AutoLogi d67fda13ab3d950403b32ca2242aee426e54472a；Zebra ZeroEval8c1485edf12c6efb5f69135a562927c5ad484059；LCB28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24；Supere31e8bf3e7089aef808be5ddecafd4538dee6e41。作者源码和许可保留在A已发布 `package_final/scoring/<benchmark>_assets/`，本实现不改写它们。

## 消费与命令

执行时设置`PYTHONPATH=src`，以下`python`指上述CPython3.12.14。`BASE`指`资产/数据/phase12/gate_a_followup_20261027T045509Z/package_final`；`OVERLAY`指`资产/数据/phase12/gate_a_qwen_alignment_20261027T065936Z/package`。

```bash
python scripts/loopscope/phase12_followup_score.py inspect --package-root BASE --overlay-root OVERLAY --output FRESH_schema.json
python -m unittest discover -s tests -p 'test_phase12_followup_scor*.py' -v
```

统一raw身份显式使用`identity + cell_id + rollout_id`；AIME还要求`rollout_index=0..63`及`rollout_id={identity}/rollout-XXX`。`cell_id`为未来独立冻结的组标识，不在本Gate挑选或默认化。schedule是完整预声明JSON列表，不从已成功raw反推分母。正式schedule必须包含每选定benchmark/cell的全题集；AIME每cell完整1920。其他任务次数必须未来明确写入schedule，本模块不替用户选择。

```bash
python scripts/loopscope/phase12_followup_score.py extract --inference-root BASE/inference --overlay-root OVERLAY --schedule FROZEN_expected.json --raw RAW.jsonl --output-dir FRESH_BLIND
python scripts/loopscope/phase12_followup_score.py score --inference-root BASE/inference --overlay-root OVERLAY --seal FRESH_BLIND/blind_seal.json --scoring-root BASE/scoring --output-dir FRESH_SCORE
```

第一条命令只读输入、schedule和raw；原文与提取决定一起封存。第二条才打开独立scoring文件，直接消费封存决定，不重提取、不自动unseal。所有输出exclusive创建，未来重评分必须新目录保留旧版。合成验证用显式`--synthetic-inputs`、`--synthetic-targets`，不能将真实标签拼成预测。

缺失/无效工程记录仍有完整身份，占计划分母且`correct=null`；环境或缺失未闭合时summary `complete=false / accuracy_percent=null`并退出3，不能当有效完整分数。模型格式/错误答案/代码TLE按冻结规则false留分母，环境故障另列；Super作者对照未闭合也不能宣称两套全部完成。各benchmark分开汇总，不拼总体accuracy/统计family；Zebra另列cell分母。

## 历史 Docker 备选方案（未实测）

以下保留本机Docker备选；本轮用户已指定并授权灵境CPU，实际采用下节namespace方案，无需安装本机Docker。本模块无宿主执行fallback，不会启动/修复旧B/C/D14任务。

在具有该runtime的授权环境中，可按以下固定Dockerfile构建两镜像（本次未执行）：

```bash
mkdir FRESH_EMPTY_BUILD_CONTEXT
cp scripts/loopscope/phase12_followup_scorer.Dockerfile FRESH_EMPTY_BUILD_CONTEXT/Dockerfile
docker build --build-arg PYTHON_VERSION=3.12.14 --build-arg 'DEPENDENCIES=tqdm==4.67.1' -t loopscope-phase12-autologi:py3.12.14-v1 FRESH_EMPTY_BUILD_CONTEXT
docker build --build-arg PYTHON_VERSION=3.11.14 --build-arg 'DEPENDENCIES=numpy==2.2.5 tqdm==4.67.1' -t loopscope-phase12-lcb:py3.11.14-np2.2.5-v1 FRESH_EMPTY_BUILD_CONTEXT
python scripts/loopscope/phase12_followup_score.py sandbox-check --scoring-root BASE/scoring --decode-private --output FRESH_execution_check.json
```

若未来使用Docker后端，仍需单独完成上述真实合成执行和167条private审核；本次通过的是下节namespace后端。镜像内记录实际Python/依赖，不能只用tag声明。Docker构建上下文只需Dockerfile（无COPY），不应将BASE、用户home或凭据发送进镜像构建上下文；可把Dockerfile复制进空的项目临时目录再build。

每次评分单独容器，pull=never、network=none、read-only root、nonroot65534、drop ALL caps、no-new-privileges、限定CPU/内存/pids/tmpfs。只挂最小adapter runtime及固定LCB作者scorer源码只读，单题payload经stdin传入；不挂仓库全树、gold整包、home或凭据。只接受本地unix Docker endpoint，拒绝远程SSH/TCP context。外层超时会删除exact自有容器，避免只杀Docker客户端留下代码执行。Dockerflags与runner guard尚未在本机实测，不能宣称隔离验证成功。

## 灵境 namespace 真实验证与消费方式

验证任务 `4989973 / job4421534 / fission21255094`，执行源码 `76cc25e0117e5e10d37bbfcc593bf3a0e3d55473`；平台2026-10-28 16:01:02至16:05:01（上海），driver244.065秒。run=`/jindofs_temp/users/557030/tflt/phase12/gate_b/v4_20261028T075256Z`，本地逐条回读与独立复算在 `.planning/phase12/gate_b_cpu_bundle_v4_20261028T075256Z/executor_final_readback/`。提交配置、准确命令数组、上传/直接回读和退出码保存在同bundle；本B没有生成模型输出或执行正式评分。

| 检查 | 实际证据 |
|---|---|
| 环境 | Auto Python3.12.14；LCB Python3.11.14/numpy2.2.5/tqdm4.67.1 |
| 资源 | CPU-8单节点；父CFS限额8CPU/内存24GiB、零GPU；可见104逻辑CPU不代表获配104CPU |
| 逐题限制 | CPU1，Auto1GiB/LCB4GiB，memsw同memory，pids64，tmp256MiB/shm64MiB；kernel控件读回且实际入组 |
| 隔离 | 新mount/PID/net namespace，uid/gid65534，CapEff/CapBnd0，NoNewPrivs1；仅lo且连接无路由；根/runtime/app只读，无Jindo/home/凭据路径及环境 |
| 清理 | 可信detached子进程确已启动；5秒超时清理3个自有进程；全部真实case及private decoder回读cgroup为空 |
| 合成 | 15/15分支符合冻结预期、13次真实执行；另2格式失败分支不执行 |
| Private | 167唯一身份与准备输入同序；105stdin/62functional；441public+6099private=6540cases，每题2至52cases，schema全有效 |

失败尝试完整保留：`4421446/4989885` 的ldd未查prefix/lib，后续证据确定为Tcl/Tk解析缺口；`4421477/4989916` 已解析全部库，但controller原mount只读；`4421508/4989947` 的私有binds/子组限制成功，preexec_fn入组异常未保存errno。最终版只在新driver mount namespace做rprivate及新bind的VFS rw设置，父限制和原mount不改；combined cpuset初始child cpus/mems确为空，继承父effective集合后trusted_entry逐controller入组成功。旧入组错误的具体errno缺失，不冒称已回溯证明。没有放宽限制或用宿主执行替代。

已验证部署入口（后续重新调度仍需相应授权，本轮不重跑）：

```bash
python scripts/loopscope/phase12_followup_cpu_start.py \
  --root FRESH_LINGJING_RUN \
  --scoring-root /jindofs_temp/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/scoring \
  --vendor-root /jindofs_temp/users/557030/tflt/phase12/gate_b/v1_20261028T070002Z/vendor
```

fresh run需已上传匹配源码的payload.tar.gz及此start.py。vendor只复用不可变离线Python档及两个wheel；实际runtime每次安装到任务专属临时目录，不改平台全局环境。start先在新mount namespace运行driver；driver先真实隔离probe，后15合成、再167private。缺项退出3；bootstrap失败另记exit1，成功bootstrap与driver均exit0。隔离验证对当次任务/节点成立，换部署后重新运行最小probe。

正式评分CLI默认Docker；后续独立评分授权下可通过统一Python API使用已验证namespace后端。先用上文CLI产生完整blind seal，再由新CPU进程部署固定runtime并调用下例。本B未执行这段正式评分代码：

```bash
export PYTHONPATH=PREPARED_MINIMAL_SOURCE/src
export PHASE12_CPU_ORIGINAL_MOUNT_NS="$(readlink /proc/self/ns/mnt)"
unshare --mount --fork --kill-child=SIGKILL PYTHON_AUTOLOGI/bin/python3 - <<'PY'
from tflt.loopscope.phase12_followup_scoring import load_inputs, score_seal
from tflt.loopscope.phase12_followup_scoring_namespace import NamespaceSandbox
sandbox = NamespaceSandbox('SCORING_ROOT', python_autologi='PYTHON_AUTOLOGI',
                           python_lcb='PYTHON_LCB', work_root='FRESH_LOCAL_SCRATCH')
if sandbox.probe()['isolation_verified'] is not True:
    raise SystemExit('isolation incomplete; do not score')
inputs = load_inputs('INFERENCE_ROOT', 'QWEN_OVERLAY_ROOT')
result = score_seal(inputs, 'SCORING_ROOT', 'SEALED/blind_seal.json',
                    'FRESH_SCORE_OUTPUT', sandbox)
if result['complete'] is not True:
    raise SystemExit(3)
PY
```

PREPARED_MINIMAL_SOURCE保持部署包内空tflt/__init__.py，避免导入模型/GPU依赖。替换Python、数据、seal与结果路径为相应评分合同的具体值；scratch与输出目录不存在才运行。逐题JSON经stdin，不挂整包gold/仓库/home；LCB只读作者源码进入sandbox。由planning裁决Gate；本thread保持可见，无存活monitor。
