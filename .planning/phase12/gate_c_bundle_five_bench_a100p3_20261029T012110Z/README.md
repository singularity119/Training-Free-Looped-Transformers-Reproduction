# Prepared A100 48-worker continuation

NOT UPLOADED OR SUBMITTED. Await explicit user command.

LoopScope Phase12 five-bench missing-only continuation. Qwen3-4B-Instruct-2507 BF16; native/loop_k2/current_t_k2_l05/loop_k3/fixed_t0_k3_l09. Auto1000/Super1000/Zebra1000/LCB167/AIME30x8, total17035. Two A100-8x-640G nodes,16 physical80G A100,quota a100_agi_large_16,packing3=48 independent batch1 workers. Preserve and reuse all valid closed raw from job4425263; only missing. Other historical raw retained as archive. Stable scan after source stops determines final missing count. Budgets32768/AIME38912,T.7/P.8/K20/generated-only additive presence1.5; unchanged fixed subset/pairedseed. Allocator cap .23 perprocess/.69 combined excludes nonallocator CUDA;10s sampled whole-card guard. Long-output memory and speedup unmeasured. PREPARED ONLY WAIT USER SUBMIT COMMAND.

Preview: python3 submit_prepared.py --bundle THIS_DIRECTORY

Only after explicit user instruction: python3 submit_prepared.py --bundle THIS_DIRECTORY --submit

Submission checks source job4425263 terminal; does not cancel it. Node0 validates closed independent records and scans paths twice, creates selection.json containing missing only. Node1 waits recovery_ready. Exact frozen population is embedded in experiment.json. Final missing count is deliberately not frozen while source still runs. All old raw remain untouched.
