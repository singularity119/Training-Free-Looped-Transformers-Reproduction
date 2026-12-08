# 用户正式配方更新：16卡、全局有效batch暂定256

最新覆盖：planning已根据用户直接指令将256定为暂定，当前先执行loopscope_phase14_gate_b_single_gpu_microbatch_supplement.md授权的三范围单卡容量/吞吐测量，不提交16卡或batch256科学桥接。以下保留早先解释沿革，不能据其“更新”措辞视为最终冻结；本次无需再等待桥接决定。

2026-11-05，用户在本executor先明确“正式训练的时候是16卡”，随后回复正式训练batch优化范围问题：“有效总batch改为256”。此要求覆盖此前正式配方的batch32提案；不回写已运行batch32 pilot，也不等于授权提交C/D。

16卡数据并行的候选：每卡microbatch16/accum1；若资源实测不容纳，则8/2或4/4。以无OOM、合理显存余量及实测吞吐确定，不以显存填满本身作为收益。不默认改变精度、loss、数据成员、seed或采用LR×8。

A的32M候选前缀77205样本对应ceil(77205/256)=302 optimizer updates，3% warmup为10；旧batch32为2413 updates/warmup73。1M前缀2390样本若batch256仅10updates/warmup1，因此旧1M短日程选参不能直接声称已经验证新正式配方。最低充分桥接验证的范围交planning冻结，不擅自追加18个pilot。

本地已准备多样本padding及microbatch参数，合成逻辑测试通过，但真实GPU梯度/吞吐和16卡拓扑尚未验证。现有云任务仍按原包运行。已按明确调用的research-gate-orchestrator协议向exact planning 01a1a694-bf18-72c1-b457-800c1c80cf38发送用户变更和桥接需求，send_message_to_thread返回确认见聊天工具回执。最终科学控制文件由planning维护。
