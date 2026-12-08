# E4B-it 校准采集

B 任务 4510225 已通过规划验收。代码包沿用该任务的依赖清单、Gemma 模型适配、eager 路径与末层 softcap。提交的模型目录为冻结的 `gemma-4-E4B-it`。项目分支为 `loopscope`，入口包位于 `/jindofs_temp/users/557030/tflt/g4ce1/`，本次结果写入 `/jindofs_temp/users/557030/tflt/g4cr/e4b/a01/`。

本地按原序比对 Gate A 记录的全部 366 个身份，使用冻结 tokenizer 重渲染，输入长度为 113 至 1900。最长题是原序索引 53 的 MMLU-Pro validation 58。先验证其 8192 生成预算和上尾缓存回放，合格的科学样本计入最终结果。随后每卡一个独立 worker，按原序索引分片，生成和回放共享同一套停止符和答案定位规则。

每条记录保留两位置的全词表熵与 KL、原始 token、位置和终止原因。预算耗尽或无明确答案的记录保留 P0，并登记 Panswer 缺失。卡型为 A100-8x-640G，共申请 8 卡，额度组 a100_agi_large_16。B 的 2048+32 测试显示约 22 decode token/s，按最重情况下的生成与回放估算约 9.5 小时，程序截止为提交后 16 小时，包含排队、加载和长序列余量。

本目录内 submission_started.json 和 receipt.json 记录实际命令及受理结果，observer 记录任务状态和完成唤醒。终态后由 C 核实覆盖、资源和监控退出，按该模型单独交规划验收。
