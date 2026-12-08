GATE_B_FINAL_AUDIT
Project/phase: LoopScope Phase13-2
Gate: B
Execution thread: 01a1e4b7-f632-7b43-b2cc-28c747a3884f
Result: AUDIT_REQUESTED
Authorized starting state: A PASS; final user amendment paired native/fused each8 A100 a100_agi_large_16 actual singleworker1, eager BF16 TF5.3, 0.02 tolerances; DEBUG_POLICY diagnosed engineering retries.
Final branch/commit/dirty: loopscope/179ce15717c9523e47075ad96f6bbb4dc03d3d3a. Other dirty .planning/README.md, phase11 control, AGENTS.md, PROJECT_MEMORY.md preserved. No push.
Files changed: stage-scoped adapter/preflight modules, scripts, targeted tests and docs. Protected wrapper/strategies/cache/config not edited.
Exact commands: final native_retry_v5/submission_started.json and fused_retry_v5/submission_started.json; bundle_v9/package_manifest.json records deploy sources. Training CLI A100-8x-640G total8 each, quota a100_agi_large_16, single primary rank/first allocated GPU. Shared commit/package.
Tests and exit codes: adapter/cache16 passed exit0 including four-start FP32/BF16 K1 multi-step; serialization/interface2 passed exit0; launch/budget7 passed exit0; diff check passed. No unrelated whole-suite rerun.
Jobs: native4503930/task5088352 COMPLETED; fused4503937/task5088359 COMPLETED. Final OSS roots .../tflt/phase13_2/gate_b/{native_retry_v5,fused_retry_v5}/.
Artifacts: PAIRED_FINAL_METRICS.json, FINAL_ATTEMPT_LEDGER.json, each final readback_complete, and /Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/Gate_B_双kernel真实预检报告.md.
Observed: both loading clean; actual generation/P0/Panswer exact within each policy; four phases x K1/K2 x3steps=24 per policy, K1 logits/cache first-pass errors0. Fused real kernel invocations confirmed with FLA0.5.0/causal-conv1d1.6.1/triton3.6.0. Two reps111/1914prompt each128tokens, maxcache2041, noOOM. Native cached27.23/27.38tok/s vs fused28.64/28.87; peak allocated8.87/9.31GiB approximately.
Material cross-policy result: identical common50token input first logits maxabs0.21875, meanabs0.03278,70593/248320 outside0.02 tolerance, argmax different. Short free generation16 vs19tokens, anchor13vs16 (both A); representative common prefixes73/25. Do not claim equivalent/interchangeable kernels. Each-policy checks pass; cross-policy disagreement reported, not hidden or tolerance-relaxed.
Deviations/repairs: failure ledger13 real jobs (7 failed,4 user-stopped,2 completed). Isolated/tmp pip, parameter pool fix, optional kernel policy, TF loading_info set serialization, BF16 K1 subtract/add identity repair. K1 now returns original output for k1/step1; K2 unchanged. All historical evidence retained.
Completed state: both ACKed, collection observer98823 exited and both locks released; final ledger all jobs terminal. Platform reported intervals x requested GPU counts sum5.6131 GPUh, not billed allocation/release time; unknown/null intervals not zero cost.
Limits: representative answers truncate128 -> both missing Panswer, semantic anchor checked on synthetic; no full8192cache or long-answer replay/packing validation; C366 budget only conditional short-cap extrapolation, not full-generation commitment. Full attention eager only, SDPA not admitted.
Actions not taken: no C/formal evaluation, no outcome access, no score-driven kernel selection, no SSH/HPC/push.
Decision requested: PASS for bounded B preflight scope; explicitly bind future kernel policy (and separately handle any SDPA change) before C. No self-declared planning PASS.
