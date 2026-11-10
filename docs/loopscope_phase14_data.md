# Phase 14 Gate A：MegaScience CPU 数据准备

当前权限与科学规则以 `.planning/phase14/loopscope_phase14_gate_a_handoff.md` 和
`loopscope_phase14_contract_v1.md` 第 2–3 节为准。本脚本不训练、不访问 gold，
不把约 32M token 前缀当成已批准的训练预算。

用户最终明确总 CPU 上限 120 指运行中与排队中 CPU 任务的申请核数合计，
不是两者各120核。操作补充1允许标准 CPU 配套内存及有界并行。
加速尝试采用 CPU-32／标准128GiB、24个 producer worker 和24个 verifier worker，
两阶段串行执行；每阶段按源序消费有界批次，最终去重、split和写盘仍由单一主进程负责。
串行/双worker合成一致性测试包含在13项数据测试中。首次CPU8尝试在下载前置步骤
发生URLError，已保留失败证据；不把错误类型本身当成DNS或证书根因。
新下载器记录安全网络错误分类，并可从固定revision的hf-mirror镜像传输；
实际传输端点单列记录，不将镜像冒称官方端点，也不改变repository/revision。

## 数据与实现

- 固定 `MegaScience/MegaScience@8df5586005374acba25aecc4f5469ce30fec605c`，
  仅保留原始显式 physics/chemistry/biology 与三个非空监督字段。
- Main448 由本地已有 gold-free 文件在内存中投影为 identity/question/choices，
  只上传投影；不打印正文或另存本地数据副本。
- NFC 与连续空白折叠后作精确题干/完整 GPQA 题干包含排除、内部题干精确去重。
  不做语义、模糊、难度或答案质量审核。
- Qwen3-4B-Instruct-2507 tokenizer 固定官方 revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`，只远端下载 tokenizer/config，
  不下载权重。使用原生 chat template，保留完整 answer，拼接原 reference_answer。
- 全部去重后候选保存到远端 `eligible.parquet`，包括超过 8192 的记录。
  8192 共同数据视图使用 PCG64/1400 分层分配 1500 dev，剩余 train 以 PCG64/1401 排序。
  保存完整 train/dev 清单、约 32M 最短完整样本前缀、train 前 128 校准清单。
- CE labels 仅覆盖 assistant 内容及 EOS；prompt、模板前缀、EOS 后模板空白不监督。
  保留完整 input_ids/labels/attention_mask，九组共同数据不按训练范围改变。

## 执行入口

本地只跑合成测试和 CLI/配置检查：

```bash
PYTHONPATH=src <python-with-numpy> -m unittest discover -s tests -p 'test_phase14_data.py'
python3 scripts/loopscope/phase14_data.py --help
git diff --check
```

`phase14_data_stage.py` 生成小型独立代码包/配置并通过既有 OSS 认证上传；
`phase14_data_submit.py` 用已核实的 quakecmd 参数数组提交一次，保存受理回执后仅终止
本地 CLI 状态等待器。通用 skill helper 暂不认识 `training_inputs`，因此使用当前
CLI help 已证实的参数直接调用，没有删除挂载参数。

容器 `phase14_data_start.py` 先检查实际 cgroup CPU/内存与零 GPU，并通过 OSS 预置
probe 及 Jindo 回写确认挂载；每 attempt 上限 6 小时，安装本 attempt 独立依赖，
串行执行以下真实数据命令：

```bash
python scripts/loopscope/phase14_data.py inspect --config <remote-config> --summary-only
python scripts/loopscope/phase14_data.py build --config <remote-config> --summary-only
python scripts/loopscope/phase14_data.py verify --config <remote-config> --from-persisted-output --summary-only
```

固定环境为 NumPy 2.0.2、PyArrow 19.0.1、Transformers 4.57.1、Tokenizers 0.22.1、Jinja2 3.1.6；
实际安装版本由远端 tokenizer evidence 记录。本地测试 Python 3.9 使用 NumPy 2.0.2。

## 远端证据与验收范围

每次使用新的 `phase14/gate_a/<attempt>` 与 `phase14/data/<attempt>`；
本地只回读配置、schema、计数、资源、聚合 summary 和 verification。

独立 verifier 新进程全量重新打开持久化候选与 removed 清单，验证源行号覆盖、
过滤守恒、规范化题干唯一、Main448 remaining=0、全部 mask/长度结构、
train/dev 题干交集、共同顺序与预算前缀。对确定性首末各 32 条重新分词比对，
不向 agent 展示任何原文或 token 序列。该检查不声称语义零污染或答案正确。

字段独立命中以全部原始行为分母；GPQA 独立命中以显式理化生行为分母；
内部去重以通过前置筛选者为分母；长度曲线以全部去重候选为分母。
这些分母会随聚合结果明确报告，互斥 first-failure 与候选数构成原始行数守恒账。

真实任务回执、资源检查与完成状态在 `.planning/phase14/gate_a/<attempt>/`。
平台 `NEW/RUNNING/COMPLETED` 都不能单独作为 Gate 成功；必须有远端成品和独立回读。
后台脚本每 60 分钟查询一次，健康状态不唤醒模型，异常/完成投递 exact executor。
本机休眠会暂停检查；CLI 入队成功不等于恢复已确认，接收方须确认事件并停止 observer。

## 已完成运行与运维修复

2026-11-05，a5_jinja_20261104T165600Z / task5026873 / job4452343完成，独立持久化回读VERIFIED，规划Gate验收另行决定。完整候选126120，8192视图126119，train124619/dev1500；32M预算候选77205条、32000636监督tokens。最终聚合证据在本Gate a5/final_readback，终态包GATE_A_FINAL_AUDIT.json。

启动显式安装Jinja2并先跑真实tokenizer合成预检。下载到云节点本地scratch，每30秒记录字节与均速，120秒无增长退出、单站1800秒上限，Jindo发布独立子进程300秒上限。可复用本Gate已成功原始文件，校验manifest版本/路径/字节后重新inspect；a5实际原始路径在a4，下载端点证据也在a4/bootstrap/network_events.jsonl，a5的默认download_endpoint_evidence字段未使用。

下载恢复阶段唯一observer每600秒检查，出现真实下载完成与inspect后改3600秒；终态ack后停止。当前observer已停止，活动CPU申请为0。原始与逐行数据始终留远端。
