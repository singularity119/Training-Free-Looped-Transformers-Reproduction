# Phase 14 Gate B：可训练 K2 运行时

当前权限与科学定义见 `.planning/phase14/loopscope_phase14_gate_b_handoff.md`
和 `loopscope_phase14_gate_b_contract.md`。GPU 预检与训练使用星云；纯 CPU
格式统计使用灵境。B 不包含正式 C 训练或 GPQA 评测。

## 旁路实现

`phase14_model.py` 只注册一份 Qwen3 模型，在 0-based 15–18 层执行两次
共享权重的 block Euler 更新，每次步长 1/2。训练显式无 KV；推理 cache
按轮次和原层分开，物理 token 位置与 RoPE 位置不会因第二轮翻倍。
非重入 activation checkpoint 的重算函数不更新 cache 或外部正则列表。
LORA、WINDOW、FULL 分别保存全部实际可训练参数；FULL 保存完整模型状态。

`phase14_loss.py` 在每题独立、最多 64 个有效 prompt 位置计算未乘 1/K 的
残差。SP 使用 FP32 SVD；FROB 使用 FP32 平方和。共同初始 `s_ref` 固定。
CE 使用有效监督 token 总数，正则使用样本×轮次数，均先求和后按整个有效
batch 归一。`phase14_train.py` 将 LM head/CE 分块并进行非重入重算，避免保留
8,192×全词表的完整训练图。

训练使用 BF16 模型/梯度与持久 CPU FP32 master weights、FP32 AdamW moments。
全 batch 梯度转 FP32 后仅裁剪一次，执行 AdamW，再拷回 BF16 前向权重；
不会每一步从已舍入的 BF16 权重重建 master。小型 CUDA 数值预检和真实训练已执行；
BF16 单样本累积与多样本矩阵运算的梯度 2% 对齐检查仍未通过，不能笼统称数值等价。

## 输入与运行

A 的 `a5_jinja_20261104T165600Z` 成品只读。灵境 `phase14_format.py` 输出
格式聚合、构造字段分段 sidecar 和共同最短完整 1M 监督 token 前缀。
诊断分段不修改原 input_ids、labels 或成员；跨边界或不能对应的 token
单列为 unmapped。真实题文、token 数组和逐行 sidecar 不回传 Mac。

用户于 2026-11-05 指定使用 Phase 13 推理同一 OSS checkpoint：
`oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/`。
权重来源记录为 `USER_DESIGNATED_PHASE13_OSS / UNVERIFIED_OSS_COPY`，不冒称
精确 HF revision，也不再下载 HF 权重。A tokenizer 保持既有 cdbee revision；
云端比较词表和特殊 token 映射，只输出兼容聚合，训练仍使用 A tokenizer。

GPU 最小预检入口：

```bash
PYTHONPATH=src python scripts/loopscope/phase14_preflight.py \
  --model-path <云端只读固定模型> --output <fresh-output> --scopes LORA
```

已扩展 WINDOW/FULL，并调用 `phase14_train.numerical_preflight('cuda')`
检查分块 CE、低学习率 master 累积和 SP/FROB 标度。真实预检结果才证明
GPU 路径；本机只做语法与小型纯逻辑检查。

校准、资源和 pilot 均通过独立配置运行：

```bash
PYTHONPATH=src python -m tflt.loopscope.phase14_train --config <runtime-config.json>
```

配置包含 mode、scope、loss、固定模型/data/format/output 路径、lr、beta、
s_ref 和 checkpoint 设置。原 batch32 pilot 从共同初始模型重起，固定 seed1401、
有效 batch32、microbatch1；最后不足 batch 不补齐、不丢弃。更新学习率列表
预先落盘，3% warmup 后 cosine 到零；正式训练不能续用 pilot 的日程或状态。

## 提交与接续

`phase14_train_stage.py` 生成实际上传的小型代码包，
`phase14_train_submit.py` 单次提交且脱敏保存回执。提交受理不明时先查重。
`phase14_train_watch.py` 是当前 B 唯一纯脚本 observer，同时观察星云和灵境；
健康状态静默，终态或连续查询故障暂停观察并恢复 exact executor。
其配置位于 `.planning/phase14/gate_b/monitor/active.json`。本机必须在线，
CLI 入队成功不等于 executor 已确认；收到后保留 ack 与处理证据。

工程失败、排队或调度成功均不代表 Gate 验收。原18槽位最终为17完整、1用户关闭，
FULL FROB 两候选选择未完成且不补跑；仅规划可判 PASS。

## 分布式补充与交付

`phase14_distributed.py` 使用两节点各8进程、共16路数据并行。每rank梯度按共同
全局监督token分母及全局样本×K分母计算；FP32 CUDA小块 SUM 后直接进入CPU
master梯度，不再除world size。裁剪、AdamW及学习率每次完整更新各执行一次。
LoRA/WINDOW为每卡32、累积1、global512；FULL按用户覆盖为每卡16、累积1、global256。

三范围最长序列三loss资源验证及自然SP吞吐已完成。新六项CE学习率比较共同使用
train前8192条、3,407,435监督token；FULL为32更新，其他为16更新，均独立warmup1
再cosine到0，从初始模型fresh开始。全dev1500/614488监督token按范围内较低CE
选出1e-5；跨范围batch和日程不同，不能称等日程比较或正式最优。

最终机器证据位于 `.planning/phase14/gate_b/final_*.json`，人类报告位于外层
`资产/报告/phase14/gate_b_final_20261106/REPORT.md`。原batch32 beta不自动转为
新配方验收；C/D及正式训练预算、完整配方仍须规划冻结和独立授权。
