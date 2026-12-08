# GPQA_FULL_FINAL

Executor 01a19b92-06a7-77c0-8653-d58f961f6915; planning 01a19b71-a6dc-7bb1-aaba-c3e385861a4c. Request planning acceptance, not self-PASS.

2688/2688 unique valid identity/arm pairs, six arms each448;0missing/0invalid. Original768 reused + formal_r1 valid1865 + repair8_r3 valid55. Original raw untouched; final_verification/blind_extractions.jsonl records original/new panel index and raw paths. Complete448 is a development extension, not independent validation.

Frozen model/prompt/input tokens/shuffle/greedy/8192 and six-arm configs unchanged. Direct input-token check, original frozen extraction replay, termination/cache/layer/diagnostic validation passed all2688. Original8GPQA detailed identities retained (48arm records/40loop cross-step diagnostics). New worker runtime matches old stored environment; model/tokenizer revision remains UNVERIFIED_OSS_COPY, no stronger provenance claim. Source fbe7f04 adds explicit448 and two-node wrapper;014cb57 adds bounded completion visibility wait only;14 initial targeted tests and7 repair tests passed, old dirty preserved. No push/gold/scoring.

Original strict blind extraction2480/2688;208 failures (Native46,LoopK2 37,C2 30,A31,B32,B-MN32). These are extraction results, not accuracy and not the separate D revised semantic parsing result.

Task5018408/job4445349 FAILED after node0 child exit0 and immediate completion FileNotFound; final node0 completion file exists. Delayed filesystem visibility is a supported inference, not proven exclusive root cause. Retained1865 valid raw. Task5018938/job4445858 cancelled at user request to reduce16→8 cards, STOPPED with no GPU start. Task5018957/job4445874 COMPLETED, start22:01:27/end22:45:18 Asia/Shanghai2026-11-03;55pairs/48workers,8A100packing6. All successful outputs retained, no scientific retries.

New-acquisition allocated cost: failed16card attempt54.173333GPUh + completed8card repair5.846667GPUh =60.02A100GPUh. Excludes prior reused768 historical cost and queue time; cancelled16card repair had no GPU start. User explicitly waived GPU preflight. Single monitor completion acknowledged and observer stopped. Fresh final evidence final_verification/summary.json and blind_extractions.jsonl; verifier seal_full.py exit0.
