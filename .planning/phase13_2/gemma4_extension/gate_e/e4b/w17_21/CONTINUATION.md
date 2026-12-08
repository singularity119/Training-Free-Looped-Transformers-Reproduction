# Gemma E4B-it Gate E [17,21)

Binding: phase13_2/gemma4_extension/control.md. Executor 01a1e770-1fbf-7452-9325-636ddff46680, planning 01a1e477-3590-7042-ae01-13cb36a554ea. Model gpt-6.2-astra medium. One independent 16 A100 task for [17,21), four benchmarks/18 groups/2143 identities. [23,27) awaits a separate instruction.

Freeze under freeze_v1, source Qwen E panel/recipes with Gemma checkpoint, template, eager BF16, EOS [1,106,50], pad0. Code under scripts/loopscope/gemma4_extension/evaluation_{worker,entry}.py and src/tflt/loopscope/gemma4_extension/spectral_evaluation.py. Reuse Gate C e4b/package02 environment and native loader. Test interpreter ../资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python from dedicated repo tflt/.

Check attempt01/submission_started.json and receipt.json before any submission. Existing receipt means the task has already been accepted. Unknown receipt means investigate, never blindly duplicate. Bundle g4e17v1, output g4er/e4b/w17_21/a01 both within oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/. Account endpoint oss-cn-zhangjiakou.aliyuncs.com. Program outer deadline 7 days, inner based on live measurements. Node0 real short native parity/Loop K1/K2/K3/spectral in actual window, longest-prompt long shape, packing trials before formal 16-GPU workers.

Use one observer in attempt01/observer, watch.py. At event create requested ACK, inspect independent task and actual cloud artifacts. On success download into attempt01/readback, run validate_readback.py, then use frozen parser/anonymous semantic full-output review, seal and score only after 38574 unique pairs. Per-model report in outer 资产/报告/phase13_2/gemma4_extension/gate_e/e4b/w17_21. Send receipt and final audit to planning within authorized workflow. Do not treat old Qwen Gate E audit as this model's result.

2026-11-19 最新：attempt01 4510523 pip 180s超时且0正式pairs。用户指定无时间上限后已提交attempt02 job4511085/page5096070。当前唯一observer在attempt02/observer，成功查询，无deadline。提交省略expireMinutes，依赖/预检/正式阶段无程序时限。包g4e17v2，云输出g4er/e4b/w17_21/a02。终态先ACK并独立查询，回读attempt02/readback，validate_readback.py需绑定attempt02，封存评分按POSTPROCESS_RUNBOOK.md，结果回本聊天。不要重复提交。

2026-11-19 attempt03 job4511128/page5096113，g4e17v3，输出 g4er/e4b/w17_21/a03。最新监控 attempt03/observer。回读及评分绑定 attempt03，预检仅统一比较用 logits 到 FP32。
