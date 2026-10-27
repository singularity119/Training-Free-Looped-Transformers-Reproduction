# Gate A FOLLOWUP 决定性证据入口

Executor：01a1774f-378d-71b2-94bf-2e20e43cd776；planning：01a1774a-a09f-7100-834a-6aa8a756f91d。
起点loopscope@0271ff8319ade705978c535a41add30ebf75dc31。本支线不改变当前C/D或原三基准验收，不继承新推理授权。

## 三项决定性事实

1. 主数据完整：AutoLogi2458（EN1575/CN883）、AIME2025两卷30、Zebra grid1000、LCB官方v5/test5 167、SuperGPQA26529，共30184唯一identity；独立辅助Zebra MC3259不并入主分母。各套input/scoring身份和原序闭合，parent直接比较68个源产物与最终包相等。10个独立作者示例与30184主题面exact/NFKC+空白对比零重叠；同题public/format样例单列。
2. 已发布并全量回读：oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/；72对象、665266854字节，72上传及3段下载全部exit0；最终72文件membership及完整字节直接相等。inference/scoring/auxiliary前缀分离，未覆盖、删除或变更ACL。
3. 原生prompt和评分参考、最小依赖/timeout/isolation规格已准备；6项targeted unittest、知识17项、LCB7文本及额外静态检查通过。未知代码、verifier、private pickle未host运行；Auto/LCB完整隔离runtime、AIME纯整数口径、Super fallback/strict-final选择仍待下游准入，不冒称完整评分已验证。

## 可直接回读的位置

外层数据root：/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/。

- package_final/：最终发布包；oss_readback/：全量真实下载。
- prepublication_check.json：68源产品比较、完整分母、10跨套示例检查。
- oss_commands.json：真实72次上传及3次下载命令/退出码。
- oss_readback_verification.json：72文件直接比较、五主分母及独立辅助分母。
- 各suite source_metadata/audit/consumption_check及逻辑post_projection_checks：固定源、身份/原序、源异常和字段隔离。
- verification_summary.json：最小测试及工程修复；autologi_verifier_static_imports.json：7374片段仅AST、stdlib依赖。

中文报告：外层资产/报告/phase12/gate_a_followup_20261027T045509Z/GATE_A_FOLLOWUP_REPORT.md。
runbook：docs/phase12_followup_data.md；总体提案：gate_a_followup_contract_proposal.md；逐套来源/评分规格：gate_a_followup_logic.md、gate_a_followup_knowledge.md、gate_a_followup_livecodebench.md。

planning在extension handoff已决定：LCB167全部保留、164严格窗仅membership参考、REPORT_MEMBERSHIP_NOT_CONFIRMED；Zebra grid1000主/MC3259辅；Auto双语及原lang保留。许可未声明/不一致处只记直接事实；原Qwen3-4B与2507、报告日期窗与精确成员继续区分。

本executor只stage/commit本支线明确新文件，不push；保留旧dirty/bundles、当前C代码/作业/monitor、D14、旧数据与planning-owned control/handoff。无HPC/SSH/VPN/browser/GPU/模型/调度/正式预测评分，不自行归档或推进下一Gate。唯一terminal及final commit由exact executor主动送planning并保留成功tool响应。
