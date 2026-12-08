# Phase 14 Gate D GPQA 三版评测

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取 skill 与 references/protocol.md，平台操作读 quake-train、lingjing-h20-eval，监控读 script-task-monitor。

用户 2026-11-08 授权 CE/SP/FROB 三份最终 checkpoint 的 GPQA 评测，并明确新建执行聊天直接执行，模型指定 gpt-6-astra / low。Planning 为 01a1a694-bf18-72c1-b457-800c1c80cf38。Executor 为 01a1b6d8-48ac-7261-b455-1f4170cbb7b4，host=local，已绑定。本文件与 control exact 绑定后开始实施、提交和运行至结果。

## 输入与协议

仓库 /Users/singularity/Desktop/tflt_digai/tflt，loopscope，当前 HEAD 014cb577e387fde976bf9b649d066f3577686c9b。保留现存 dirty，允许本次评测必需旁路入口、配置、针对性验证、打包上传，禁止自动 Git commit/push/reset/stash。

共同 OSS 根为 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/train/gate_c/。唯一三个模型为下列目录下 checkpoint/，均为最终第 487 步。
- CE c8_epoch_ce_adam8/formal_full_ce_epoch1/
- SP c8_epoch_sp_adam8/formal_full_sp_epoch1/
- FROB c9_epoch_frob_adam8/formal_full_frob_epoch1/

Planning 2026-11-08 已独立回读各 result.json 和 reload.json，三组均为 487 updates / 124619 unique / 51704065 supervised tokens / 61776129 total tokens / tail203；fresh_process=true、allclose=true、max_absolute_error=0；每份 weights.pt 8822979232 bytes。首次 GPU 加载验证发布权重、配置及真实 Phase14LoopModel 路径，复用 phase14_model.py 的 load_checkpoint 和已验收分轮 KV 推理，K2/window15–18/Euler 1/2。原始底座为现有 Phase13 OSS Qwen3-4B-Instruct-2507，UNVERIFIED_OSS_COPY。权重仅云端加载，不下载本机。

输入沿用 /Users/singularity/Desktop/tflt_digai/资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json，由脚本读取，保持 448 identity 和显示选项顺序。agent 不阅读题文、答案、生成正文或逐题 correctness。仅三组各448，共1344条 fresh 生成。使用 phase14 contract v1 第7节评测模板及严格末行 Final answer parser，0-shot 单user原生chat模板，BF16、greedy、batch1、max_new_tokens8192、相同EOS。运行前冻结模板、parser及合成例，输入不按组截断。推理仅加载训练权重与正常loop，不施加训练正则干预。

用户本次“测一下GPQA”授权生成与评分整体。全部1344有效运行记录、identity覆盖与答案提取封存后，独立脚本才连接既有获权gold映射，agent仅看汇总。缺失或损坏为invalid，仅missing/invalid允许fresh补跑；截断及未解析保留，不因结果重生成。报告C/W/U/N、C/N、(C+U)/N、提取率、截断率、长度和成本。此次三组比较按描述性报告，不套用旧十配置/九项Native显著性family。Native及其他训练组不在本次请求内。

## 资源与执行

评测在灵境，星云仅训练。用户最新指定每个评测任务8张A100，额度组 a100_agi_large_32，实例 A100-8x-640G，train_node_num=8。CE/SP/FROB各独立任务，可并行合计24卡；该授权覆盖此前全Gate合计8卡及旧额度组配置。现场核资源权限与官方镜像，受理前核去重。CPU辅助最多32核/128GiB。基于本模型实测内存安全选择worker并发，不能直接搬用旧phase13六worker经验。最小同入口真实checkpoint加载、缓存生成和写出预检通过后自动全量，不再等用户批准。可同一任务先预检后全量。三组统一运行环境，记录训练与推理环境差异。

复用 phase13_gpqa_retest 的调度、OSS部署、有效记录续跑逻辑，但三组使用Phase14 runtime；不得把Phase13Runtime当成本模型。输出放新独立 phase14/gpqa/<run_id> OSS 根，机器证据 .planning/phase14/gate_d/，用户报告外层资产/报告/phase14/。无额外训练、HPC任务、其他项目任务修改。先必要预检和去重，实际提交后立即记录receipt；文档补充不阻塞受理。

低风险工程修复和同科学配置fresh重试已授权，保留失败证据，仅补缺失/无效。每次失败先核实际原因，不盲重提。正式受理后建立唯一纯脚本observer，正常静默，终态唤醒exact执行聊天继续核验和评分。事件发送遵守工具的用户授权要求，无法自动回传时保留可读交付并报告路由限制。最终GATE_D_FINAL_AUDIT交planning，包含三组覆盖、模型来源、配置、结果汇总、运行成本与偏差；executor不自判PASS。
