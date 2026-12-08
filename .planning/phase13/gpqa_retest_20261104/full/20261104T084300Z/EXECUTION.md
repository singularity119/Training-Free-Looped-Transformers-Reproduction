# Gate F full acquisition — submitted, awaiting runtime evidence

Executor: 01a1a5b4-5753-7d22-b9a4-3595933fa33e. Planning: 01a19b71-a6dc-7bb1-aaba-c3e385861a4c.
Current state: EXECUTING; not a Gate terminal or PASS. User directly confirmed old checkpoint path, CLI submission, all cross-thread messaging and ordinary operation authorization in this executor chat.

## Submission

- Task 5025910 / modelTrainingJobId 4451394; expr_g18_i4_v1_r_20261104164300.
- URL: https://aispace.alibaba-inc.com/#/train/traintask/detail/5025910
- CLI receipt and bounded API reread: NEW. No Pod/model-load/raw evidence yet.
- 8 A100, A100-8x-640G, a100_agi_large_16, shared memory16G, region zhangbei; 48 independent batch1 workers.
- Official quake torch-2.2-cuda121-cudnn8-centos7-train-v2.0, isolated torch2.3.1+cu121 / transformers4.51.3. Image listing confirmed A100 compatibility. Actual image/runtime still pending.
- Existing model /jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507. Three weight shards and tokenizer/config filenames listed on OSS; no weights downloaded. Model/tokenizer revision remains UNVERIFIED_OSS_COPY.
- 18×448=8064 fresh outputs, wave1=2688 then wave2=5376. User-authorized direct full; independent preflight skipped and packing6 unmeasured in this runtime.
- Chinese purpose/model/scope/output description supplied in verified CLI model_task_desc field; exact parameters in submission.json.
- oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase13/gpqa_retest/20261104T084300Z
- Output /jindofs_temp/users/557030/tflt/phase13/gpqa_retest/20261104T084300Z/output; bootstrap evidence /jindofs_temp/users/557030/tflt/phase13/gpqa_retest/20261104T084300Z/bootstrap.

## Source and validation

loopscope@014cb577e387fde976bf9b649d066f3577686c9b plus uncommitted Gate E/F entry changes. No commit/push. Historical tracked dirty and protected core retained unchanged. Platform hxt Git is bootstrap route only; deployed regular files are actual runtime.

Changed source: phase13_gpqa_retest module, start/worker/bootstrap scripts and focused test file. Explicit existing_phase13_oss source preserves file/architecture/runtime checks while removing false exact-revision receipt requirement. user_authorized_direct_full admission records the user's override without invented preflight evidence. Bootstrap adds interpreter selection and setup/start/failure receipts.

11 focused tests: existing Torch CPU environment11/11 (delegated narrow local subtask); independent system Python9 pass/2 tensor skips. git diff --check exit0, protected diff empty. Package-only imports, config validation and AST checks exit0; two mandatory schema imports were found missing and added unchanged before submission. Initial local build parent-path error repaired before successful package creation. Original preparation untouched.

32 deployed files directly downloaded to readback and compared byte-for-byte equal, including full gold-free input; no digest created. File lists source_files.json plus source_files_supplement.json. Runtime payload excludes unrelated dirty scoring code. Only authorized gold-free pool used; no sealed mapping/gold/scoring.

## Monitoring and continuation

Exactly one current monitor: PID11576, monitor/watch.py, interval3600s, exact executor route. Prior PID10874 stopped with verified command and released lock before readable event-ID adaptation. process-verified.json confirms current PID, lock, successful API query, active=true and empty outbox. Template10 local tests passed; real notification end-to-end awaits a real event and agent acknowledgement.

Normal polling is quiet. Failure/completion wakes exact executor via codex queue --resume; monitor never resubmits. Host must remain awake/online. Read monitor/continuation.md on wake; verify attempt state, acknowledge event, diagnose or collect/validate raw, then deliver final Gate packet to planning. Platform success alone is not acceptance. No scoring authority.

First submission report visibly delivered to planning via send_message_to_thread, response {threadId:01a19b71-a6dc-7bb1-aaba-c3e385861a4c}. Final terminal packet is not yet due.
