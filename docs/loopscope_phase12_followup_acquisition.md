# 五基准盲采集

权限与科学合同以 `.planning/phase12/loopscope_phase12_gate_c_five_bench_handoff_20261028.md` 为准。
原三基准代码和封存保持只读。新入口 `phase12_followup_worker.py` 复用原数值运行时，
按显式 schedule 运行 160370 个 response。LCB system 与 Super 单 user 五例 CoT 保留。

采样为 T0.7/top-p0.8/top-k20；generated-only unique additive presence1.5 在三个 warper 前应用，
运行时记录实际 processor 顺序；repetition penalty1.0。每 record 重新设 paired seed：
`20261026+64*canonical_index+rollout_index`。普通输出32768，AIME38912，原生EOS不变。

每个成功 raw 先闭合独立 `records/record-NNNNNN.jsonl`，再闭合 `progress/progress-NNNNNN.json`；
恢复与封存以独立 raw 对象为准，聚合 stream 只作便利副本。原文/token/工程证据均保留，不携带 extraction。
长单条每4096个 generated-prefix tokens 闭合纯标量 `generation-progress/`；node 每60秒闭合 GPU 采样，
采样峰值不称连续真实峰值。解析失败由后续盲提取记录，不被当成可重推的缺失。

单 H20/指定 quota 的预检使用人工文本：五组64tokens，再 Native32768、C2/F338912，
各长案例完整 nativechat 输入至少5419tokens，强制输出到 cap，使用正式相同的 producer。
必须实际核验96G设备、processor顺序、全部长token数组、零OOM与至少20%显存余量。
预检完整闭合后才能以同一 runtime commit 提交八 H20 全量；默认 packing1。
packing2须另有实测并发峰值/吞吐准入，不能仅凭 packing1 峰值或内存估算启用。

2026-10-28 用户随后明确“不要预检，直接挂全量8卡”，覆盖上述 GPU 预检先决条件。
本次可用 `--phase formal --user-waived-long-preflight` 直接构建八卡任务，记录
`USER_WAIVED_LONG_PREFLIGHT` 与长预算内存/吞吐 `UNMEASURED`；保持 packing1，不伪造预检通过。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_followup_acquisition.py' -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_followup_worker.py' -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_followup_launch.py' -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_followup_seal.py' -v
python3 scripts/loopscope/build_phase12_followup_bundle.py --output-dir FRESH --attempt five_bench_preflight_TIMESTAMP --job-name expr_p5_i4_v1_r_YYYYMMDDHHmmss --phase preflight
```

只将 fresh bundle 的 runtime.tar.gz、start.py、experiment.json 发布到其明确 OSS prefix，逐字节回读。
`submission.json` 是实际 quakecmd 参数；提交一次并保存受理任务ID，未明确受理先按精确名称核实，禁止盲重提。
正式构建用 `--phase formal --preflight-root EXACT_PASSED_ROOT --source-commit EXACT_PASSED_RUNTIME`；
共享 HEAD 被 B 推进时仍导出通过预检的同一 runtime，不因无关提交重复预检。

终态先删除唯一 monitor 并确认续办，再以 executor 直接独立核验/恢复；同范围工程失败保留证据并 fresh missing-only。
`phase12_followup_seal.py prepare` 预声明完整 schedule 并只选择缺失；`close` 用本地 SQLite 流式去重验证完整 raw，
逐条调用 B 已有纯盲提取器，原文和两套 Super 决定闭合后再独立回读。不打开 scoring 根。
最终 `sealed/blind_seal.json` 使用 B 的既有 schema，可供后续独立授权评分消费。
没有真实长预算吞吐前，不将旧 BBH 条数吞吐换算新任务 ETA；物理 GPUh 按实际卡数乘平台运行时间计算。

## 2026-10-29 缩量与 packing2 准备包

用户本轮只要求准备，不授权停当前任务或提交新任务。新主矩阵为17035：Auto1000、
Super1000、AIME30×8、Zebra1000、LCB167，各五组。Auto/Super分别以20261029和24261041
对原始canonical index作Python Random.sample无放回uniform抽样，恢复原顺序；精确身份写入
population_plan，不能按完成速度、预测或分数挑选。原canonical index/64间距seed/rolloutID保持。

现有raw全部保留。主面板交集直接复用；主面板外raw建立带source_path的独立额外资产索引，
不删除、不重推、不混入主分母。最终missing在旧任务终态后生成；准备阶段的计数只是快照。
启动前后两次比较闭合对象路径集合，变化时保留证据并停止建立缺失清单。

新资源计划为标准H20-8x/8卡/原quota，每卡2个独立batch1进程，总并发16；native allocator
请求expandable_segments，每进程allocator限额35%（合计70%），不包含全部CUDA/context占用。
10秒整卡采样超过80%会保存工程失败并清理进程，保留闭合raw；采样不保证连续峰值安全。
新并发长形态与加速均UNMEASURED，不能把内存上限当预分配、实际占用或提速证明。

准备包内使用subset.scoring.v1盲封存schema，标明AIME8、每cell240均值分母；旧B的64次
完整性入口不能直接用于新主面板。C只复用纯盲提取规则，不修改B评分或读取gold。

```bash
# 默认仅预览，无网络、OSS发布、提交或取消
python3 scripts/loopscope/phase12_followup_submit_prepared.py --bundle /absolute/prepared_bundle
# 仅未来用户明确授权提交、且旧任务已终态后，才加 --submit
```

未来启动后依据真实并发16进程的预算readback、整卡采样、闭合记录与实测tokens/s核验；
双长输出/长prompt与稳定吞吐未闭合前不称packing2合格或2倍加速。若发生allocator OOM或
headroom失败，停止该attempt、保留全部成功记录，依当时授权作fresh missing-only修复；
不更改科学长度、sampling、模型、seed，也不自动扩大卡数或无声降并发。
