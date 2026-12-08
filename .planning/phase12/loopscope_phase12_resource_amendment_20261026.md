# 用户资源与准入修订
用户最新明确：“预检任务一直排队，不要管了，直接上全量，额度组a100_agi_large_16 16卡a100”。
覆盖此前formal H20/h20_agi_large及B GPU预检通过才可进C要求。正式配置改为灵境quota_project=a100_agi_large_16、总16A100，采用A100-8x-640G两个8卡节点。科学矩阵、模型、8192、数据/prompt/parser/统计不变。用户豁免等待独立GPU smoke，不得伪称GPU预检已PASS。直接提交全量任务，正式任务内正常初始化/拓扑/写出验证不构成另排队的预检Gate，不另起smoke。
B已有20项CPU测试、8583实际tokenizer完整投影及42915样本16rank互斥覆盖证据；planning直接读取CPU evidence和start/launcher/worker确认。B按用户豁免关闭，状态PASS_CPU_GPU_WAIVED；仅保留其monitor停止和终态交接收尾权，禁止新增代码/提交/作业。排队job4413527不取消、不等待、不接管，不把其输出纳入formal；原executor暂停monitor。
C独立executor负责必要A100适配与正式入口：已知worker H20硬编码、smoke start单卡/1740s/合成限制必须隔离替换为正式路径，不能直接拿smoke包运行全量。允许这些Phase12旁路工程改动，保护数值core/旧实验。
