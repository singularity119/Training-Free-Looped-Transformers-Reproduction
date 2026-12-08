# SP numerical diagnosis and conditional continuation

User explicitly requested diagnosis, direct repair, continuation of all three GPQA groups, and script monitoring on 2026-11-08.

d1 CE/job4465566 and FROB/job4465570 completed with RAW_COMPLETE_448 each; retain and reuse. d1 SP/job4465569 and d2 SP diagnostic/job4465600 FAILED before any formal GPQA generation. d2 aggregate evidence is in d2_sp_diag_20261108/sp/readback/cache_diagnostic.json: all3 greedy argmax and40slot topology checks agree; only step2 has1/151936 violations at original atol.125/rtol.02, maxabs.1875. This alone does not prove a rounding cause.

d3 preserves the original BF16 failed report and adds same-weight FP32/math-SDPA, TF32-disabled synthetic cache/full-prefix comparison at atol1e-4/rtol1e-4. Formal admission requires strict FP32 closure, all cross-precision greedy choices equal, and restoration of original BF16 parameters, original buffers and all backend settings. This is an explicit revised engineering acceptance basis, not a claim that original BF16 allclose passed. Original BF16 tolerance and formal generation path remain unchanged. Actual reference results are pending.

On reference success, continue SP448 automatically. After its raw seal, a separate CPU script process verifies all1344 records across d1 CE/FROB and d3 SP, writes aggregate_barrier before first gold access, and scores once. Cloud results: d3_sp_precision_20261108/sp/scoring/summary.json plus barrier, gold_access and per-item artifacts. Agent may read aggregate summary only. If scorer fails after SP448, preserve SP generation and repair scoring only, never regenerate valid outputs.

Use the existing single monitor at d1_20261108/monitor; point SP receipt/root to d3 after acceptance. Other two completed receipts stay in its manifest. Interval600, quiet healthy checks; exact executor self-wake. All attempts retained, no commit/push, no gold accessed during diagnosis.
