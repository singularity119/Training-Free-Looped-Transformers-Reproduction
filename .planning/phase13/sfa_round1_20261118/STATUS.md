# Phase 13 SFA 首轮采集状态

执行范围为双策略、四题集、64 格、34,608 个正式唯一键。历史输入对齐见 INPUTS.md，独立 CPU 增量核验见 VERIFICATION.md。

用户最新指定短预检用小卡池 A100，提交命令省略 quota_project。正式用 a100_agi_large_16，共 16 张 A100，两次申请串行。

| 阶段 | 证据 |
|---|---|
| 工程 | 单独的 SFA 白名单、worker、16 个配置、同题确定性 Gaussian、独立打包及缺失键续跑入口。保留旧默认 SVD。 |
| 预检 | 2026-11-18 11:31 灵境已受理。任务 5093516，Job 4508600，名称 expr_ss_i4_p1_r_20261118113004，小卡池单 A100；中文任务描述已随 model_task_desc 提交。 |
| 预检运行和回读 | 小卡池实际为 NVIDIA A100-SXM4-80GB。各题集最长 prompt 分别为 2819、2615、393、879 tokens。8/8 真模型生成回读闭合，缺失、重复、无效与异常均为零。两策略的拟合次数为 1/2；目标位置实际改变、非目标位置零变化，decode 零重拟合。证据在 attempts/smoke_20261118113004/readback_20261118T035657Z/verified/verification.json。 |
| 正式受理 | 2026-11-18 11:58 任务 5093557，Job 4508637，名称 expr_sf_i4_p1_r_20261118115717。额度 a100_agi_large_16，双节点各 8 A100，共 16 卡。预检峰值 9,080,668,160 B，历史全长峰值 11,983,126,528 B。采用每卡 5 个独立 batch-1 worker，共 80 个。中文说明已随 model_task_desc 提交。正式包的入口、源码和输入已与通过预检的包直接逐文件比对。 |
| 正式生成和回读 | 14:12 脚本观测任务 5093557 / Job 4508637 为 STOPPED。用户确认手动终止，灵境本次正式采集结束；平台未返回启动时间或节点运行标记。该停止事件已确认，后续由已在运行的星云任务承担本轮采集。 |

## 星云 16 卡离线推理试跑

用户于 2026-11-18 追加独立星云试跑。星云使用 SecureAGI 的 secureagi_common_l20z_cn1040 弹性队列，通过 MDL 提交推理 Python 入口。任务 ID 为 01a1ecfe5cdac79d26580d27430a893d，双节点各 8 张 L20Z，每卡 5 个 batch-1 worker。复用原 OSS 权重、原冻结 prompt/token IDs、双策略 16 组和每题 8192 token 上限，共 34,608 个键。星云采用平台 PyTorch 2.6.0/CUDA 12.8 与固定 Transformers 4.51.3/tokenizers 0.21.1；灵境采用 A100 与 PyTorch 2.3.1/CUDA 12.1。两份结果各自写独立目录。

截至 13:12，星云已实际执行离线推理。两节点实际各分到 8 张 NVIDIA L20Z，调度 80 个独立进程。两个节点的固定抽检样本分别生成 1,059 和 1,983 个 token，prefill 拟合次数分别为 1 和 2，decode 重拟合为 0，cache 长度连续。随后在 16 个 GPU 槽位中，已有 14 个槽位各自至少一条首题结果通过元数据核验。34,608 条全量采集尚在运行，5 分钟脚本继续。回执与证据在 nebula/attempts/formal_20261118125014/ 下的 receipt.json、monitor.json、first_generation.json、sixteen_gpu_probe.json。

17:41 原作业被平台抢占，平台自动重启时已有节点目录导致 FileExistsError，原任务终态 FAILED。用户暂停后于当日恢复。原任务 3,952 条 GPQA 记录全部通过逐题回读核验，重复、无效和意外键均为零，证据在原目录 recovery_readback_20261118T094825Z/verified/verification.json。

星云已受理续跑 01a1ee2ee2f4eaccc13a1b7b4ad7ace5，目录 nebula/attempts/resume_20261118182041。首次查询为 QUEUEING，后台脚本每 5 分钟检查。仍用 16 张 L20Z，仅补 GPQA 3,216、MMLU-Pro 19,248、LogiQA 4,096、BBH 4,096，共 30,656 条。各节点再次被平台重启时，会使用新的输出目录，逐条核验并跳过本节点前次写出的有效结果。最终合并使用 nebula/code/readback_union.py 对续跑及原任务结果一起验收。
