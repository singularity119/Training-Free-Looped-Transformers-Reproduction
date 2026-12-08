# B_RESOURCE_READY_UPDATED — 非终态，资源硬截止仍有平台缺口

2026-11-16。Executor=01a1e4b7-f632-7b43-b2cc-28c747a3884f；
planning=01a1e477-3590-7042-ae01-13cb36a554ea。
本补充回应gate_b_resource_review，不是Gate终态，也未提交任何任务。

## 结论与修正

依赖安装现已纳入包内同一程序deadline，相关CPU检查通过。
**撤回初版“每次分配<0.5、两次≤1 GPU-hour”的硬上限承诺。**
平台初始化及释放延迟仍无确定上界；未取得可验证的精确job停止接口，不能用600秒
observer或程序退出代替平台停止/资源释放证明。

最终准备commit=`b8b783f65aed23936bf1de8ffe26a7083a9a8705`，未push；
包 `gate_b/bundle_v2.zip`，59,987 bytes/19文件，替代v1作为待授权执行包。
原v1/输入/CPU证据保留；原tracked dirty及控制文件未改。

## 任务级超时/停止的实际证据

只读检查本机已安装客户端：
`/Users/singularity/.local/share/quake-client/bin/quake-train-client-1.0-SNAPSHOT.jar`。
常量核验保存 `gate_b/timeout_client_inspection.json`，扫描53个应用class，未发现
stop/cancel/kill/terminate的openapi路由。既有项目脚本只有状态查询，无可信stop命令。

- `SubmitTrainJob.defineArgs`字节码offset992–1019的链为
  `addArgument("--expireTime", "-expire_time").help("任务过期时间")`，没有dest调用。
- 构造器offset466–519读取`Namespace.getString("expire_time")`，调用
  `ParameterUtils.parseToMinutes`，正值合入`common_config.expireMinutes`。
- `parseToMinutes`有正则`^(\d+)\s*([mhd]?)$`和m/h/d分支。
- 因参数名字映射未经动态解析验证，且存在camelCase/underscore差异，不能认定
  `--expireTime 20m`实际生效。没有为了试参调用提交API。
- 可提出直接`--common_config '{"expireMinutes":20}'`避开该名字映射的候选请求，
  但**其服务端接受、起算点、是否覆盖Pod初始化、停止与资源释放延迟均未验证**。
  它是待受理回显核验的请求字段，不能用作已证明的任务硬截止。

未找到停止接口的准确URL/方法/认证/请求体，故没有编造`quakecmd stop/cancel`，
也没有写一个可对猜测URL发请求的“停止脚本”。目前无法提供机械保证的精确job停止方案。
如果用户坚持整次分配严格<30min或累计≤1GPU-hour，**提交准入仍不满足**；必须先恢复
可核验的平台任务级截止/停止能力。仅同意程序deadline不足以满足这个资源硬上限。

## 已实现的程序边界与依赖入口

平台不显式设置requirements_path，也不请求平台安装包。唯一由本包控制的安装步骤为：
`entry.py → run_bounded.py → bootstrap_env.py → preflight.py`。
平台自身默认bootstrap、镜像拉取等行为没有验证，仍计入未知启动开销，不冒充已被本包限时。

提交前冻结`deadline_unix = submission_started_unix + 1500`，通过training_start_params
传入`--deadline-unix`，不得在容器启动后重新起算。它从提交开始计时，比任何随后资源分配
起点更早；排队也消耗预算，可能令本次预检未运行便过期，这是有意的保守行为。
程序入口后child预算=min(1440秒, deadline_unix−当前时刻−5秒)，剩余≤0直接exit124，
不启动pip/模型。此预算覆盖依赖安装和整个预检；超时对本次child进程组SIGTERM，5秒后
仍不退出则SIGKILL。该本地进程操作**不是停止平台job**，不承诺资源在此刻释放。

bootstrap先要求镜像Python>=3.11、原Torch2.10.0；记录原torch import位置，然后执行：

```text
<image-python> -m pip --isolated install --disable-pip-version-check
  --no-deps --no-compile --only-binary=:all: --target <fresh-attempt>/deps
  --index-url https://mirrors.aliyun.com/pypi/simple/ --timeout 15 --retries 0
  -r <bundle>/scripts/loopscope/phase13_2/requirements_gpu.txt
```

pip子步骤总timeout180秒，并被外层更短剩余预算覆盖。requirements固定A环境的31个
Transformers默认依赖；no-deps不让pip自行加装依赖，only-binary禁止源码构建。
target是新attempt专属目录，不安装/卸载/升级镜像site-packages；列表无Torch/Triton/
NVIDIA/FLA/causal-conv包。覆层只通过子进程PYTHONPATH启用，安装前后torch origin须一致。
实际CUDA、visible GPU=1、Torch/Transformers版本与无fused扩展继续在权重加载前核验。
未实跑Linux镜像pip；真实wheel可用性/ABI若失败，保存attempt并停止，不替换vendor栈。

命令形态：

```text
python /jindofs_temp/users/557030/tflt/p132b2/entry.py
  --checkpoint /jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B/
  --attempt-dir /jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt01/
  --deadline-unix <提交前固定的submission_started_unix+1500>
```

新包部署提案改为`.../users/557030/tflt/p132b2/`，短entry路径仍47字节；未上传。
镜像/单H20/batch1/数据/科学参数沿用初版，不自行换卡或额度组。

## CPU验证

`venv_gate_a/bin/python -m pytest -q tests/test_phase13_2_budget.py`：4 passed in0.08s。
覆盖排队/初始化消耗剩余预算、过期入口不启动任何child、pip只安装隔离target且无vendor
包、超时只对自身进程组TERM→KILL，记录platform_allocation_bound=false。
实际用系统python调用bundle_v2/entry.py、deadline=1、无效checkpoint，exit124；
`cpu_expired_entry_v2/process_exit.json`为entry_deadline_already_expired/child_started=false。
未启动pip、模型或GPU。CLI help、py_compile、git diff --check均exit0。
未重复原生数值/缓存/A全套测试：本次没有修改科学或模型路径。

## 更保守、可向用户呈现的选择

首选保持资源硬上限要求：继续不提交，待平台可核验deadline/停止能力恢复。不是要求用户
再次批准CPU准备；这是具体资源合同尚无法兑现。

若用户明确接受一次**有成本不确定性的受监督准入尝试**，可采用以下不同合同：

- 只申请1张H20、仅1个attempt，**无自动重试**；第二attempt不在本次授权内。
- 保留固定官方quake镜像候选、明确model_task_desc、hxt-tflt入口及独立包路径。
- 提交候选common_config.expireMinutes=20并检查回显，但不宣称其截止效力；
  application绝对deadline为提交+25min、入口后最多24min+5s，目标分配<30min。
- 机械状态观察改为30秒一次（仅此短准入），请求timeout10秒；从提交25min起，无论
  NEW/RUNNING/查询失败，输出一次deadline事件唤醒本executor，禁止重投。正常观察不唤醒。
  此observer只可通知，**不能承诺停止**。需要用户具备该精确任务页的停止操作作为人工兜底，
  不允许把其他任务/浏览器/SSH权限隐式纳入。当前未创建observer。
- 不给有限“最坏GPU-hours”。单卡实际分配时长=
  `未知分配到入口开销 + 实际程序时长(受上述上限限制) + 未知终止/释放延迟`。
  因第一项/第三项及人工响应无已证上界，**理论最坏预算没有可证明有限上界**。
  正常目标<0.5 GPU-hour只是估计；以实际allocation/release evidence记账，单价仍未知。
- 若用户不接受该不确定性，不能把“目标30min”视为同意“可能超额”，保持未提交。

这份更保守提案限制attempt数和程序行为，不假装解决了平台资源硬截止；planning可据此
一次性说明可执行范围、取消缺口和用户需要承担的选择，不需无限重试资源网页。

## 哪些只能在一次明确授权的受理尝试中验证

| 项目 | 当前证据 | 获权后决定性证据 |
|---|---|---|
| 单卡权限/额度 | 历史H20规格，无实时余量 | 单卡请求的明确受理或明确拒绝；不证明已分配 |
| 实时可调度性 | 未核实 | 实际分配/Pod事件；排队不能当可用库存 |
| 镜像可拉取 | 历史quake配置、registry401 | 目标平台成功拉取/容器启动 |
| Python/Torch/CUDA/fallback | CPU准备、镜像名称 | 加载前runtime.json与GPU可见数 |
| loader/ABI/真实模型身份 | metadata/CPU fixture | 同包实际loading_info及运行检查 |
| expireMinutes效力 | 客户端字段与候选显式请求 | 回显不等于截止；需过期/资源释放事实或权威服务契约 |
| 停止API/释放时限 | 无可信接口、无上界 | 平台权威接口与权限/停止确认；当前未闭合 |

资源/部署/停止均仍锁定。没有作业ID、GPU使用、上传、push、SSH、外部浏览器或正式outcome。
