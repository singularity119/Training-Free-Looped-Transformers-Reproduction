# Gate E 环境与来源准备（2026-11-04）

状态：PREPARATION_ONLY。未安装本地/云环境，未下载权重，未写云资产，未创建任何云任务。该目录全部是待执行方案；`submission.preview.json` 外层明确为 DRAFT，不能作为提交配置直接执行。

## 已核对的最小证据

- 当前 `quakecmd --help` 和 `quakecmd train --help` 已只读执行。两者 exit=255，完整帮助后均为已知 `HelpScreenException`；不是服务端连通性或资源权限验证。`train` 当前明确支持 `--model_task_desc`、`training_start_params`、`train_node_num`（总卡数）、`training_inputs`、`quota_project`、`benchmark`，未列独立状态查询命令。
- 旧成功单机配置来源：`.planning/phase13/gpqa_full/expand_20261103T024500Z/repair8_r3/submission.json`。工号557030、需求10923、`hxt`平台代码路由、Jindo挂载、benchmark、A100-8x-640G/8卡/quota16沿已有配置准备；这些不证明今日需求状态、额度或平台权限。`code_url` 是平台引导仓库，真正运行的TFLT增量必须独立打包并记录source revision及本轮变更，不能声称本地未推送文件已进入该Git路由。
- 官方 [PyTorch历史版本安装页](https://pytorch.org/get-started/previous-versions/#v231) 明列2.3.1的cu121 wheel源。首选脚本在官方cu121镜像的Python3.10下建立不继承系统包的venv，显式安装torch2.3.1+cu121/Transformers4.51.3，固定直接依赖并保存完整实际安装清单；不用全局pip替换平台环境。
- 官方镜像完整名称来自本轮已冻结计划及规划2026-11-04直接读取的[官方镜像列表](https://aliyuque.antfin.com/mteedoc/wuzg7l/yacr566g5sh49i3v)。本子任务没有再次打开内部页面、拉取镜像或验证容器。CUDA12.1镜像为Python3.10/Torch2.2/CentOS7基础镜像，其本身不是目标Torch2.3.1环境。
- 已从[HF精确revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)及精确revision API只读读取config、generation_config、tokenizer_config、权重索引和文件大小。目标为36层/hidden2560/BF16/Qwen3，三个权重分片，tensor总字节8,045,591,552；详见`model_metadata_readonly.json`。未获取任何权重文件。常见本地HF缓存路径目标文件搜索未找到完整快照，不能据此断言机器其他位置一定不存在。
- 原OSS副本仍为UNVERIFIED_OSS_COPY。`acquire_exact_model.py` 是待后续授权执行的精确revision下载程序；它只在新目录接受HF snapshot_download成功、API revision一致、完整文件清单/大小和索引分片闭合后写`provenance.json`，同时记录model和tokenizer revision、实际文件名及source_url。不补写旧副本来源，也不新增内容摘要要求。

## 后续可执行路径

1. 用户另行授权模型下载/资产写入后，在网络允许的执行环境使用已固定huggingface-hub版本运行：
   `python acquire_exact_model.py --destination /fresh/path/Qwen3-4B-Instruct-2507-cdbee75f17c01a7cc42f958dc650907174af0554`。失败目录保留，不将其标为complete；新尝试用fresh路径。若本地下载再传云，传输完成后按receipt的完整文件清单和大小回读；不上传`.cache`目录，权重与receipt进入新的独立模型资产路径。
2. 首选容器镜像：`reg.docker.alibaba-inc.com/algorithm/quake:torch-2.2-cuda121-cudnn8-centos7-train-v2.0`。在计算节点本地磁盘执行`bash setup_cu121.sh /verified/python3.10 /fresh/local/venv`；不能预先把平台解释器路径写死。引导程序继续使用平台解释器完成Jindo/解包，GPU worker始终使用返回的venv绝对解释器；worker只依赖已挂载文件，不要求在隔离venv中导入Jindo扩展。
3. 保存安装日志、实际Python patch版本、pip freeze、torch导入路径/CUDA build、driver/cuDNN、TF32、attention backend、可见GPU和挂载可读证据。脚本的CPU import成功不等于GPU兼容性成功。旧bootstrap的`tarfile.extractall(filter='data')`仅较新Python3.10 patch支持，不能直接假定该镜像可运行旧入口；新入口应按实际Python能力选安全解包实现。
4. cu121若有具体不兼容证据，先做有界根因修复（解释器路径、隔离库路径、可用wheel/网络或入口依赖）；失败再按已授权条件选择官方`torch-2.10-cuda128-cudnn9-rocky9-train-v2.0`。`setup_cu128_fallback.sh`以system-site-packages venv保留vendor Torch，锁住现有全部accelerator packages，只安装Transformers4.51.3/Jinja2，并核对Torch2.10.0+cu128。保留首选失败证据，18组统一使用最终环境；禁止按成绩选择或混跑两种环境。
5. 本轮新bootstrap、runtime代码、prompt、manifest、无gold题池和精确来源模型按新run_id在Jindo路径准备完成后，才把`submission.preview.json`的占位项替换成真实文件/时间。主入口为`phase13_gpqa_retest_start.py --config <absolute_json> --execute`；本地inspect是默认行为。平台entry_file应是经过本轮核对的引导脚本，负责选定venv解释器再启动该入口。预检和正式任务分别使用准确中文描述。

## 尚未验证，进入GPU预检前须闭合

| 条件 | 当前证据/待完成 |
|---|---|
| 完整精确revision模型与tokenizer | 仅官方元数据闭合；下载、挂载内完整文件/来源待授权执行 |
| 镜像/运行时 | 未拉取镜像；Python patch、wheel安装、动态库、cuDNN、CUDA模型加载及SVD未实测 |
| 输入和代码分发 | 主线程新入口及448题无gold输入准备中；尚无本轮云端bundle/staging |
| 资源与需求 | 固定a100_agi_large_16、8张A100、单机A100-8x-640G；实时余额/权限/需求状态待查，不扩大资源 |
| packing | 从1 worker功能预检起；2、4按实测，6仅实测稳定才采用；不能继承旧每卡6worker |
| 提交权限 | 用户“先不要提交”仍有效；准备验收不自动解除禁令 |

## 成本测量与后续验证

后续授权GPU后，功能预检至少覆盖Native、LoopK2、C2、A、B、B-MN、K3 Loop/Fixed/Current，并保留prefill/decode、layer/KV、方向bank生命周期和逐题输出回读证据。功能短生成只证明通路；packing必须包含代表性长输入/长生成的实测峰值。预检总时长小于30分钟，超时或不能覆盖8192预算则诚实保留资源代表性限制，不能用短输出承诺完整预算无OOM。

测量按runtime family及packing记录：实际GPU数、allocated/reserved峰值、NVML设备占用峰值、OOM数、prompt/生成token数、prefill和decode墙钟、每worker吞吐、并发总吞吐、模型加载和环境建立时间。每卡各worker独立model/tensor state，batch固定1，不做跨组batch。

第一批2688、第二批5376、总8064条；最大生成token为66,060,288。先由实测family总token/s和每题prefill成本估计两批GPUh区间，再报告实际长度分布修正值。单机8卡实际占用卡时为8×节点活动墙钟小时（含安装/加载/空闲）；有效计算卡时与申请卡时分列，排队墙钟另列，实测计费规则/价格未知时不虚报金额。按组长度和K2/K3差别加权，不能直接套旧60.02卡时。预检期间不读答案正确性，不因性能或成绩改变18组成员。

静态验证：`bash -n setup_cu121.sh setup_cu128_fallback.sh`、`ast.parse(acquire_exact_model.py)`、JSON解析；这些不执行安装或下载。实际验证回执见`static_validation.json`。
