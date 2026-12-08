# Gate F有限交付验收
Decision=PASS_WITH_DECLARED_LIMITATIONS_CLOSED
Executor=01a19744-72df-74f0-a538-38bf02592fcd
本决定验收按planning明确要求的冻结invalid有限交付，不表示25组全部取得完整准确率。
planning直接读取combined_summary.json，独立验证25组C+W+I=N，总17035、invalid31；所有I>0主accuracy为null，数学上下界计算正确；17组完整、8组不完整。模型结果未重推/重提取，31异常不转0、不修原生verifier，完整分母保留。Auto20源缺函数+8候选触发异常与LCB3functional runner异常分别披露；LCB缺堆栈不认定具体根因。
C2/F3在三套完整主口径均低于Native，代码两套即使未决全部判对其上界仍低于Native相应下界/实测值；这是描述性比较，非显著性结论。云任务FAILED源于incomplete exit3，不代表5835未执行。有效明细保留云端，无需重复全量下载/核验。计算与有限报告交付完成，评分数据complete=false保持；未来修规则/补判须另行用户决定，不自动新增任务。
报告=资产/报告/phase12/gate_f_20261101T1400/REPORT.md；机器摘要combined_summary.json；31异常证据INVALID_EVIDENCE.md及invalid_diagnostics.json。F报告监控已退出，无剩余轮询；F执行权关闭、保持聊天可见。
