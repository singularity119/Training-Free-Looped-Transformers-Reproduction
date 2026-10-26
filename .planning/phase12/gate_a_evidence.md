# Gate A 决定性证据入口

Executor：01a1774f-378d-71b2-94bf-2e20e43cd776；planning：01a1774a-a09f-7100-834a-6aa8a756f91d。
起点 `loopscope@503adc74abc06c4863a8ffe5c1dc59d03037fe90`，起点和基础只读commit祖先检查exit0。既有README/Phase11 control dirty及所有bundle完整保留。

1. 完整8583题（1572/500/6511）、唯一identity、gold独立且全量直接源回溯：外层 `资产/数据/phase12/gate_a_20261026T0910Z/source_trace_and_readback.json`；具体源id碰撞、全部原生重复、示例零重叠在 `package/preparation_report.json`；源target异常在 `source_annotation_facts.json`。
2. Fresh OSS URI `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/`；inference与scoring独立，8对象上传、2次完整递归回读均exit0，全部文件名和完整文本直接相等。逐条真实命令/退出码在数据root `oss_commands.json`，完整回读在 `oss_readback/`。
3. 合同提案 `loopscope_phase12_contract_proposal.md`；模型/调用链/资源未知事实在 `gate_a_resource_facts.md`；固定Math依赖、参数及12项合成证据在 `gate_a_math_scoring.md`。资源未授权不阻碍A交付。

最小验证：`PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_data.py' -v` 6项exit0；prepare CLI `--help` exit0；完整verify exit0；Math12/12合成exit0。精确命令及输出在数据root `verification_commands.json`；失败及恢复在 `failure_notes.json`。Git staged diff check和提交身份在最终terminal包。

人类交付：外层 `资产/报告/phase12/gate_a_20261026T0910Z/GATE_A_REPORT.md`（含完整27任务逐项N/答案类型、异常源索引/组合JSONL行与资源限制）；runbook `docs/loopscope_phase12_data.md`。

仅新增本Gate专属文件；数值core/旧phase11/AGENTS只读；未推送、不操作Alibaba平台、不连接HPC、不运行GPU/模型/正式预测或评分、不接管D14、不进入B。子任务仅Math合成规格和资源事实，均由本executor整合；唯一terminal由本executor主动送planning。
