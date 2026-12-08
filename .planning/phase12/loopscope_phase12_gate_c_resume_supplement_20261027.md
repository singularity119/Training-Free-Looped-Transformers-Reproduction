# Gate C missing-only续跑与有界packing补充
EXECUTOR=01a178d6-056c-7992-9675-45cd06c8d6d0
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
2026-10-27；planning直接读取执行线程用户消息01a17af5-fa8b-7542-ad0f-fc82db72fdc7：用户已手动中断，要求检查完成数、相同额度组16卡续跑，并增加显存利用。本补充覆盖旧packing1上限，但不改科学。

1. 核对job4415979/task4983742终态，分类USER_CANCELLED（平台事实另记），停止旧monitor并保留确认。原root只读保留。完整回读关闭后的可见工件，按冻结(identity,cell)验证statusOK、原配置、完整JSONL/必需token字段。parsefail但生成成功仍是有效记录，不为格式差重算。半行、工程失败和真正缺失单列；不把文件不可见直接叫作没有运行。统计42915总体、三bench×五组已保留/无效/缺失，证明成功集合与续跑集合互斥且并集完整；若未能恢复的已算记录需重算，如实报告保存损失，不能声称全部恢复。
2. 授权同Gate C fresh missing-only续跑：quota=a100_agi_large_16、总16A100，原模型、BF16、8192greedy、batch1、seed、独立模型/缓存/方向状态不变，无gold/score。不需要新Gate或重复用户确认。每次成功项从新调度集合排除，不能用中断当理由全量重算。
3. 授权同GPU多个独立worker的有界packing，允许1至4 worker/GPU；初次最多2，增加至3/4前须有同A10080G、对应Loop/C2/F3及代表性长输入+8192尾部的实际峰值和稳定吞吐证据，保留至少20%显存余量。用户约10GB观察不等于尾部峰值。若旧输出无足够尾部证据，先在新正式job内用missing记录的可保留小批量测量；不得另排独立smoke或更改科学长度。未取得足够证据保持1并发继续，不假装高并发已验证。提升必须实测改善/保持吞吐，不能仅为占满显存。每个worker独立模型、batch1、随机seed与输出路径，不共享数值状态、不引入TP/vLLM/跨cell batch。
4. 记录并发、各进程/整卡峰值、吞吐、GPU-hours和OOM；OOM保留attempt，降低packing仅补缺失/无效记录。同卡任务数与全局logical worker/rank分配需确保无重漏，不能沿旧16rank取模后复制同分片。
5. 授权Phase12旁路的分片关闭与进度写出修复：结果按有界chunk关闭（优先每条或小批完整记录）并生成独立关闭progress快照，包含计数/elapsed/当前identity与token数但无gold/accuracy；节点leader日志需能进入平台日志，避免全部stdout困在未关闭Jindo流。首批写出后从OSS独立回读完整成功记录及progress，确认可观测再扩展同job队列。新路径复用旧已保存结果通过显式合并，不覆盖旧文件。定向验证包含中断后完整/半行区分、missing-only、packed worker分配及closed chunk回读；不扩全仓测试。
6. 原handoff的fresh工程修复、提交、监控、终态路径继续有效。新真实job后唯一full60min heartbeat绑定新job及所有保留attempt roots；健康不变静默。用户中断不是工程失败或科学失败。完成后跨attempt统一封存完整42915，只有后续D可读gold评分。D14/B作业与HPC边界不变，浏览器例外不自动扩大。
