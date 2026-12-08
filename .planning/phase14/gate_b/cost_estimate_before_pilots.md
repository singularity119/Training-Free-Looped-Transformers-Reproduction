# B pilot前资源与成本估算

三范围×三loss均已完成最长train序列4352、64 prompt位置、micro1/effective32上尾实测，无OOM。LoRA/WINDOW峰allocated约9.65/10.90 GB，FULL约19.63 GB（reserved21.01 GB）。全部使用单L20Z及CPU FP32 master AdamW，不外推多卡。

用各范围每update上尾耗时向上取整50/51/86秒，按实际prefix2390样本、75updates估算：每pilot训练约1.04/1.06/1.79 GPUh。18个pilot（每范围6个）训练保守规划约23.38 GPUh；另预留每pilot 2 GPUh用于模型启动、dev1500、初末128诊断及保存，共约59.38 GPUh规划值。该额外预留未经pilot实测，不是硬上界；队列等待不计GPU计算，平台分配空闲开销另报。每workload超时6小时，失败须人工诊断，不自动续跑或扩预算。

若C采用A的32M候选前缀77205样本，ceil(N/32)=2413updates；九组（每范围3组）按同一上尾update估算训练约376.03 GPUh，另加九组启动/诊断/dev/保存开销（暂预留18GPUh），合计约394.03 GPUh。该估计偏保守，实际短样本分布可降低训练耗时；用B实际pilot再修订。C仍未获权，此处仅成本建议。

估计依据为readback中b6/b9/b10/b12的resource result.json；既有工程/校准/失败开销不包含在上述未来预算中，终态报告单列。首批CE六个pilot采用3个单GPU任务，各范围内两档依次fresh运行，合计申请3GPU。
