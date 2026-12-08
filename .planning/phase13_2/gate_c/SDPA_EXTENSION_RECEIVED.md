# 四组扩展已接收并绑定

更新：planning已送达并绑定loopscope_phase13_2_gate_c_sdpa_amendment.md；control ACTIVE_SUPPLEMENT已指向此文件。C已读取，现授权四组1464成员统一采集，eager两路完成后才提交SDPA两路，每波最多16A100，D独立选窗。下文等待绑定是历史接收记录。

2026-11-17，B线程转达用户追加指令；C通过read_thread直接核验B聊天原始用户消息01a1e5a6-f983-7db1-a31e-d8e12a978c80：先完成现有两路，再改SDPA重提两路，其他配置不变，共四组选窗比较。

四组为native/eager、fused/eager、native/sdpa、fused/sdpa。仅full attention backend改变；原始任务保留，不提前取消、不覆盖。新增两路须独立名称、路径、deadline并做最低充分SDPA兼容验证；B的eager PASS不证明SDPA。

收到时control与handoff仍仅eager、ACTIVE_SUPPLEMENT=NONE。C已送planning01a1e477-3590-7042-ae01-13cb36a554ea请求绑定补充和C采集→D四组选窗顺序，send_message_to_thread返回同ID/isError=false。此为科学范围协调，不是Gate终态BLOCK。补充到达前不改或提交SDPA；现有eager与singleton observer继续。

未来eager两路完成唤醒时，先核验最新control/handoff/补充，不能按旧732完成条件提前提交Gate最终包。C不自行跨到D。
