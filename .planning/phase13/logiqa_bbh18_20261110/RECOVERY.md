# Active recovery: known master failure, surviving worker node

## Current attempt repair5, 2026-11-16 16:57

User terminated job4502573; API confirmed STOPPED with no training start.
User requested hxt-tflt, a100_agi_large_32, eight A100. Branch verified by
git ls-remote. Fresh package repair5_20261116165644 uses single-node bootstrap
and 48-worker routing; CPU validation assigns all 2836 unique pairs exactly once.
Model, prompts, generation and per-GPU packing unchanged. Uploaded config,
bootstrap, both modified launchers and pairs reread byte-for-byte matched.
Task5086906/job4502647 accepted NEW at16:57:06. Runtime not yet verified.
URL https://aispace.alibaba-inc.com/#/train/traintask/detail/5086906
Monitor now targets repair5. Earlier repair5_20261116165627 and
repair5_20261116165635 are local preparation-only directories, never submitted.

## Current attempt repair4,2026-11-16 16:46

User supplied packaging log proving repair3 failed because remote branch hxt no
longer exists. alicode-api whoami verified huangxutao.hxt; git ls-remote confirmed
hxt absent and hxt-aigc present at1d3be705fb87457fa7d9295f3a74dbe4b89eeb9f.
Changed only packaging branch to hxt-aigc and fresh run paths. Mounted runtime files
compared byte-for-byte equal to repair3; same2836pairs. No push or branch mutation.
New task5086791/job4502573 accepted NEW at16:46:47,16A100 a100_agi_large_32.
URL https://aispace.alibaba-inc.com/#/train/traintask/detail/5086791
Root repair4_20261116164619; monitoring active.json retargeted to new receipt.
Earlier failure's runtime and resource settings were not its cause; inference never
started. Packaging completion and actual new model execution still need verification.

## Current attempt repair3,2026-11-16 16:34

User requested immediate16A100 inference on a100_agi_large_32. Live API confirms
repair2 COMPLETED on2026-11-10 19:21:26, both node completion receipts1536each and
3072 raw objects. Original formal1 raw list stopped at3309 objects onNov10 17:16:23;
full local revalidation gives3308 valid,1 empty JSON record. Original platform FAILED.
Monitor recovery override incorrectly treated absent node1 terminal artifacts as
permanent RUNNING; removed this override and retired old two-job monitoring.

New repair3_20261116163344 uses unchanged successful repair2 bootstrap/launcher,
fresh paths and2836 missing pairs =9216-3308-3072. Original invalid record retained
and its pair included. No gold read. repair2 complete raw still requires final full
readback/verification before scoring; its3072pairs are excluded from repeat inference.
Task5086656/job4502484 accepted NEW at16:34:14,16A100 quota a100_agi_large_32.
URL https://aispace.alibaba-inc.com/#/train/traintask/detail/5086656
Critical uploaded config/pairs/bootstrap directly reread matched. Browser unavailable
on current check; no claim of live free quota. Server admitted requested quota/spec.
Final acquisition union must use formal1 valid3308 +repair2 valid3072 +repair3 valid2836.

## Current attempt repair2,2026-11-10 17:41

repair1 failed before inference on bootstrap shared parent FileExistsError; both
pods Error verified via contract21440317, zero output objects. New task5053266 /
job4474968 accepted NEW at17:41:19, root repair2_20261110174044. Same disjoint3072
pairs,16A100, old8 remains within explicitly authorized temporary24. Bootstrap
parent now single-writer as well as group ancestors. Evidence DIAGNOSIS.md in run.
Monitor repair/active.json now targets4474968; original node1 monitoring unchanged.
No model start or real Jindo validation claimed yet.

## Superseding authorization and submission 2026-11-10 17:19

User explicitly approved temporary24A100: old surviving8 plus new16, immediate
submission. New task5052910/job4474753 accepted NEW, start null, at17:19:02.
URL https://aispace.alibaba-inc.com/#/train/traintask/detail/5052910
Active repair root repair1_20261110171835, only3072 missing pairs assigned to old
node0 wave2. Original node1's3072 wave2 assignments explicitly excluded by original
96-worker routing (ranks48..95), saved in surviving_node_pairs.json. First wave3072
already validated; final union will be3072+3072+3072=9216. No overlapping generation.
3308 valid records at preparation snapshot; one live node1 file was in-progress
and is excluded from retained verification, not used or retried by this new task.
Final readback must reacquire all old-node results after it completes.

Same official image/model/runtime,6 independent batch1/GPU and frozen parameters.
Shared-directory single-writer barrier test passed; uploaded config/pairs/launcher
direct readback matched. Runtime confirmation remains pending actual new execution.
Same unique monitor now runs check_both.py for old node1 and new task. PID42612.
Earlier wait-only plan below is superseded. No old task cancellation or deletion.

2026-11-10 17:15 Beijing. Event job-4473839-failed-runtime_failure acknowledged.
API task FAILED at17:10:20, but live contract21436840 shows master-0 Error and
worker-0 Running; OSS record list continues to grow. Do not infer GPU release from
FAILED alone. Do not submit prepared retry while the surviving node is active.

Root cause: wave2 worker8 FileExistsError at shared group ancestor
groups/K3_current_t_lambda0.1 during recursive mkdir on Jindo. Other47 node0 workers
received launcher SIGTERM; no OOM evidence. First wave completed3072 records.
Readback validated3127 records at first snapshot, then3149 were downloaded; later
records continue arriving. Gold and answers have not been extracted or scored.

repair.py builds missing-only package and verifies retained identity/prompt/tokens,
config/runtime/generation evidence. New launcher makes node0 sole creator of shared
group/attempt/workers ancestors; node1 waits for ready marker plus directory visibility.
Two-thread initialization test and two-node CPU routing passed. Cloud/local raw list
closure deliberately failed because surviving node produced more output.

repair1_20261110171151 is uploaded but NOT SUBMITTED. Its6089 missing-pair list is
stale. After node1 stops, refresh readback and rerun repair.py into a new fresh root,
recheck stable cloud/local raw coverage, then submit under existing16A100 quota32
authorization. Keep all old outputs and abandoned package evidence.

Unique monitor retains same directory and acknowledgment, now observes node1
failure/complete. Scheduler FAILED stays visible in latest.json but monitoring state
is running while waiting for this known surviving node. Node1 terminal wakes exact
executor for verification and continuation, not Gate acceptance or automatic resubmit.
No cancellation, replacement, new GPU request or protected core change performed.
