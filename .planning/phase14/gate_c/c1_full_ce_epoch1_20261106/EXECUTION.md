# Gate C c1：提交与继续入口

2026-11-06，exact executor `01a1add5-e4f2-7382-8693-9e387dd3c802`。
当前为已受理排队，尚未证明开始训练或完成。终态由本 executor 验证，不能据本文声明 PASS。

- Nebula task：`01a1add7de114c60fcbced8640d0bd09`。
- 名称：`expr_ms124619_qwen4b_v1_ce_full_epoch1_20261106063235`。
- 2 worker × 8 GPU，L20Z 队列 `secureagi_common_l20z_cn1040`，已使用弹性队列。
- 准入分页 100/100/70 条全部终态，原非终态0，新申请16；无其他项目排除项。
- 实际运行包：本目录 `package/`，源 HEAD `014cb577e387fde976bf9b649d066f3577686c9b`，既有 dirty 保留；没有提交或推送。
- 只读模型继续 `UNVERIFIED_OSS_COPY`。数据和模型未下载本机。

## 最小增量与验证

`phase14_distributed_data.py` 增加 full_epoch 参数，保留 B 默认8192路径。
每global256按连续rank切片，尾203为11rank×13和5rank×12，保留原train顺序。
`phase14_distributed.py` 复用FP32 chunk SUM归约及CPU master AdamW；每步按真实全局监督token归一。
同入口预检首256与尾203，两次真实更新，保存与独立子进程合成输入重载；随后重新加载原初始模型、重设seed1401并新建optimizer，正式487步日程W15/cosine472。
正式初末完整dev1500，最终检查成员与token总数、487更新、末203，保存最终checkpoint、tokenizer/base_config并独立重载。

已运行（exit 0）：

```
python3 -m unittest discover -s tests -p test_phase14_epoch.py
python3 -m py_compile src/tflt/loopscope/phase14_distributed.py src/tflt/loopscope/phase14_distributed_data.py scripts/loopscope/phase14_train_stage.py scripts/loopscope/phase14_train_start.py
git diff --check
python3 scripts/loopscope/phase14_train_stage.py --gate c --run-id c1_full_ce_epoch1_20261106 --scopes FULL --workload-config configs/loopscope/phase14/gate_c_full_ce.json
python3 scripts/loopscope/phase14_train_submit.py --bundle .planning/phase14/gate_c/c1_full_ce_epoch1_20261106 --submit
```

2项合成测试覆盖完整唯一顺序/尾批、不等token归约公式、487步warmup/cosine。
真实CUDA预检仍由已提交job执行，不把本地测试当作GPU证据。

## observer与交付

唯一observer目录 `../monitor/`，PID77237，已核对命令、独占锁和首次真实查询QUEUEING；每3600秒正常静默。
终态/连续3次查询错误时先暂停，再通过codex queue唤醒exact本线程。CLI入队不代表agent已执行；接收后核实事件并写ack。
本机进程依赖主机在线，尚未实测终态端到端唤醒。

云bootstrap：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/gate_c/c1_full_ce_epoch1_20261106/`。
云训练：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/train/gate_c/c1_full_ce_epoch1_20261106/`。
读取仅限聚合证据；不能读取真实题文、token或gold。

提交回执已通过research-gate-orchestrator协议发送planning `01a1a694-bf18-72c1-b457-800c1c80cf38`；工具返回isError=false及相同threadId，属于可见送达。
最终尚未发GATE_C_FINAL_AUDIT；仅成品验证完成后发送唯一终态。不进入D。
