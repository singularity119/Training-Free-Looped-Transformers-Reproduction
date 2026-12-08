# Gate B A100/default提交授权

2026-11-16，用户对单卡一次、程序截止与平台释放限制的明确答复：“允许，直接提交灵境a100吧default额度组”。本补充覆盖B handoff准备-only锁定及此前H20提案；不改变科学范围。

EXECUTOR=01a1e4b7-f632-7b43-b2cc-28c747a3884f；PLANNING=01a1e477-3590-7042-ae01-13cb36a554ea；Astra/high。

授权立即部署并提交一次灵境预检：gpu_type=A100、train_node_num=1、quota_project=default、batch1/单进程、region=zhangbei、shared_mem16G/disk128G、framework=pytorch、elastic=0。默认组按CLI真实语义传入：优先显式default，不擅换保障组；若客户端明确以省略表示default，记录该证据与最终回显，不凭猜测改组。既有规格A100单卡80G/12CPU/48G为参考，实际以受理及runtime证据为准。

执行包gate_b/bundle_v2.zip，源commit b8b783f65aed23936bf1de8ffe26a7083a9a8705。允许上传到oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/p132b2/，直接回读关键入口/参数，源路径非空已有不同内容则新后缀不覆盖。挂载/jindofs_temp:jindo:jindo-lake3:/other_sample；入口/jindofs_temp/users/557030/tflt/p132b2/entry.py；checkpoint只读/jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B/；新输出/jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt01/，已存在则保留并选fresh后缀。允许读取本次输出/日志与依赖隔离target写入，不下载全权重到本机。

镜像沿已准备reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0。用户此次直接提交授权允许通过一次受理/拉取/加载前检查核实镜像、额度、运行时，不再等待不可访问页面，不声称这些已核实。固定Torch2.10/Transformers5.3、BF16/eager/native torch fallback；包内隔离依赖安装，不替换Torch/CUDA。镜像/环境不符保留证据并停止模型执行，不静默换栈。

云Git若平台要求，用户指定仓库git@code.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git分支hxt-tflt；实际代码来自独立包，不push全项目。若服务端仅接受历史gitlab别名，可在明确格式拒绝及同repo对应核验后使用兼容code_url，保留原Git remote，不改变分支。阿里API操作先读本机README/whoami，不泄露token。

范围为既定短合成真实权重验证、四相位K1/K2缓存事务、原生generate逐step对照及双位置replay，另两条校准长度代表各最多128生成tokens。无正式outcome或全366采集，不据短测试宣称8192形态/packing已通过。描述写入已核实model_task_desc：使用指定OSS Qwen3.5-4B BF16权重，验证P0/Panswer原生逐步生成与混合cache-first事务，并测量两条校准长度代表的显存及吞吐；单卡A100/default，输出预检证据。

仅1个实际GPU attempt，无自动重试。提交前固定deadline_unix=submission_started_unix+1500；保持bundle入口/安装/预检统一deadline，候选common_config.expireMinutes=20按已准备请求并记录回显，但不宣称平台硬释放保证。目标15–25分钟，单价与分配释放延迟未知；此前两次≤1GPU-hour硬承诺不适用。提交若明确未创建可运行job，允许修正字段格式并重新请求同一逻辑attempt；响应不明先按精确任务名回读去重，不盲重提。有真实job后失败不自动另起GPU attempt。

真实job存在即绑定脚本observer，短预检30秒机械只读查询/10秒请求timeout；正常静默，异常/完成/提交25分钟deadline一次唤醒executor并ACK。observer不修改其他任务，不猜测停止API。deadline时先确认自身进程与平台状态，需人工任务页停止则立刻给精确链接/ID，不能声称程序退出已释放资源。不创建模型轮询automation。回报任务页ID与真实job ID、A100/default/实际卡数、描述是否写入、deadline与监控路由；后续唯一GATE_B_FINAL_AUDIT或真正BLOCK仍送planning并确认。
