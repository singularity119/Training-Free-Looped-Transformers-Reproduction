# GATE_C_FINAL_AUDIT — Phase13 Preflight-and-Development

Result: **AUDIT_REQUESTED**. Executor01a19b92-06a7-77c0-8653-d58f961f6915 → planning01a19b71-a6dc-7bb1-aaba-c3e385861a4c. All3840 frozen fresh pairs generated and blind extraction sealed. No gold/correctness access; no GateD execution. Only planning issues PASS.

## Completion and verification

| Item | Observed result |
|---|---|
| Frozen identities / arms |640identities × Native/LoopK2/C2/A/B/B-MN |
| Unique infrastructure-valid outputs |3840/3840;640perarm |
| Missing / invalid / duplicate successful pairs |0 / 0 / 0 |
| Frozen extraction replay |3840records agree with frozen parser |
| Input consistency |640prepared inputs identical between full shards; all3840raw input_token_ids match |
| Detailed diagnostic identities |48;288records across six arms;240loop records with t0→t1 evidence,48Native N/A |
| Cache / prefill / decode / original-layer counts |All3840validated; no decode refits; loop banks released |
| OOM |0 across all completed preflight/formal workers |
| Formal generated tokens / length terminations |4,582,179 / 57 |
| Blind extraction success / failure |1614/3840 (42.03125%) /2226/3840 (57.96875%) |

Infrastructure-valid means the raw generation, token/EOS contract, identity, runtime evidence, diagnostics and deterministic extraction replay passed; it does **not** mean the extracted answer exists or is correct. Parse failure means frozen extraction_status is neither `ok` nor `unique_valid`. Length termination is the frozen `truncated` field, counted once perpair. These are different properties, not exclusive partitions. No accuracy has been computed.

The high parse-failure count follows the already-frozen strict v1 contract; GateA acceptance explicitly anticipated this limitation and requires separate extraction rates. In particular LogiQA has1512`invalid_answer`,15`no_explicit_final`,9`ok` out of1536; this is not an infrastructure failure or evidence for changing parser after observing output. Do not rerun successful pairs or silently use historicalv2/manual judgments.

| Stratum | Records | Extractable | Parse failures |
|---|---:|---:|---:|
| GPQA Main |768|700|68|
| LogiQA2 |1536|9|1527|
| BBH logical_deduction_five_objects |384|345|39|
| BBH tracking_shuffled_objects_five_objects |384|142|242|
| BBH boolean_expressions |384|180|204|
| BBH date_understanding |384|238|146|

Each row denominator includes all frozen identities in that stratum across sixarms. Detailed cell counts are in `verification/sealed_manifest.json`. Scientific claims must be limited to this frozen output protocol; parsing success is not answer correctness or semantic capability.

## Runtime and resources

Branch`loopscope`, final immutable runtime commit`bf308cecf7551a66615523d5b446416d57549d9b`. It changes sixPhase13 files only: phase13_start.py, phase13_coverage.py, phase13_worker.py, phase13_runner.py, and two focused testfiles. Runner4/coverage3 targeted tests passed during preparation; preflight actual cloud program470.76s was below30minutes. No producer/launcher/runtime code changed after preflight. Full resource/sequence exception is the user's explicit16card remainingFULL authorization, recorded by planning in `loopscope_phase13_gate_c_full16_supplement.md`.

All formal worker envs directly agree: NVIDIA A100-SXM4-80GB, total85,094,825,984bytes, BF16, Python3.12.13, Torch2.10.0+cu128, CUDA12.8, Transformers4.51.3. Official Lingjing image`reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0`. Model mount`/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507`; provenance remains**UNVERIFIED_OSS_COPY**, not claimedHF revision equivalence. Frozen8192/greedy/chat/tokenizer/EOS and intervention configuration unchanged.

| Attempt | Task / job | Allocated / active GPUs | Packing | Formal pairs | Platform runtime | Allocated GPUh |
|---|---|---:|---:|---:|---:|---:|
| preflight1 |5015667 /4442941|1/1|1|0 (6separate probe)|522s|0.145000|
| canary1 |5016695 /4443659|1/1|1|4|942s|0.261667|
| packing4 |5016811 /4443765|1/1|4|4|1425s|0.395833|
| packing6 canceled |5016977 /4443931|4requested/0observed|6planned|0|No training start; userSTOPPED|Not charged as observed GPU runtime|
| full16 shard0 |5017238 /4444189|8/8|6|1916|9526s|21.168889|
| full16 shard1 |5017239 /4444190|8/8|6|1916|9403s|20.895556|

Full jobs each A100-8x-640G/quota`a100_agi_large_32`,48independent workers perjob,96total. Shard0ran2026-11-02 23:07:34→2026-11-03 01:46:20; shard1ran23:07:36→01:44:19, Asia/Shanghai. Both COMPLETED. Two full jobs42.064444GPUh; formal including retained canaries42.721944GPUh; including preflight42.866944GPUh. Formula=`allocated_cards×(platform_end−platform_start)/3600`; no queue/CPU-packaging time counted. These are observed allocation-time estimates, not billing invoices. Canceledjob had no starttime and emptyruns/OSS; do not label the user's cancellation an engineeringfailure. Unknown pre-start accounting is not inferred.

Packing6 executed successfully with noOOM. Full-run perGPU sums of sixworker peak_reserved maxima range58.72–66.00GB. Overall single-worker maximum11.259609088GB. These are allocator bounds, **not measured simultaneous whole-device peaks**, and exclude CUDAcontexts/non-PyTorch allocations. No continuous whole-device telemetry was sealed; this limitation remains. Worker env`packing=1` refers to its isolated process context; bootstrap commands and attempt_complete prove actual sixprocesses/GPU. No packing7 safety claim. No additional GPU work is required for GateC.

## Evidence and seal

Local base: `/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase13/gate_c/`.

- `full16_20261102T145828Z/verification/summary.json`: independent3840coverage; missing-pairs.json and invalid-records.json are empty.
- `full16_20261102T145828Z/verification/blind_extractions.jsonl`:3840write-once blind extraction rows, each points to its exact rawrecord and attempt; no gold field.
- `full16_20261102T145828Z/verification/sealed_manifest.json`: perstratum/arm counts, costs, runtime and allocator bounds.
- `full16_20261102T145828Z/verification/worker_evidence.json`: all101formal workers (1+4+48+48), summaries/env.
- `full16_20261102T145828Z/verification/input_consistency.json`: direct input-ID comparison.
- `canary1_20261102T102729Z/readback/`, `packing4_20261102T111103Z/readback/`, `full16_20261102T145828Z/shard{0,1}/readback/`: rawrecords, diagnostics, commands, input inventories, completions and environment. Preflight excluded from formal verification.
- OSS prefix`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase13/gate_c/` mirrors those immutable attempt names. Full shards bootstrap/runs/completion were read back successfully; existing cloudraws remain authoritative remote copies. No gold/scoring path read.

Exact final verification: `PYTHONPATH=src python3 scripts/loopscope/phase13_coverage.py --panel .planning/phase13/gate_a/panel.jsonl --runs <canary1/readback/runs> <packing4/readback/runs> <full16/shard0/readback/runs> <full16/shard1/readback/runs> --output-dir <full16/verification>` exited0. `python3 <full16/seal_results.py>` exited0; all3840 inputIDs directly compared and passed. Download commands for both runs/bootstrap/completion exited0. No model generation was rerun during validation.

## Protected state, monitoring, and next owner

Five historical tracked dirty files remain unchanged by thisGate: `.planning/README.md`, `.planning/phase11/loopscope_phase11_control.md`, `src/tflt/__init__.py`, `src/tflt/loopscope/phase12_followup_scoring.py`, `src/tflt/loopscope/phase12_followup_scoring_knowledge.py`. Historical untracked assets retained. No push, HPC/SSH/VPN, oldphase edits, model download, gold join, correctness scoring or new scientific matrix.

One fullobserver watched bothjobs. Completion event`completion_job-4444189_job-4444190` received andackcreated; exactoldPID78424 stopped, cached--once recordedagent_acknowledged/inactive; lockrelease verified. Old canceled observer61323 also stopped. No activeGateCmonitor remains. Final terminal delivery goes to planning and is recorded separately. RequestplanningPASS or one bounded material repair; GateD may start only under planning's independent authorization. Keep thischat unarchived.
