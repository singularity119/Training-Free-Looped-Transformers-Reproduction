# User-authorized full16 remainder

2026-11-02 user explicitly canceled job4443931 and requested a100_agi_large_32, first8then16cards, then confirmed remaining FULL workload rather than canary. Latest request supersedes canary staging. Old jobSTOPPED, no trainingStartTime and runs/ objectcount0; no successful outputs to salvage. Preserve original attempt and stopped monitor. No other jobs canceled.

Two single-node8GPU tasks preserve the existing validated launcher: A100-8x-640G, quota a100_agi_large_32;8activeGPUs×6independent workers=48 per job,96overall. Same bf308cecf7551a66615523d5b446416d57549d9b, officialTorch2.10-cu128 image, model/tokenizer, frozen640panel/6arms/BF16/batch1/8192. Single source/model provenance remainsUNVERIFIED_OSS_COPY. No gold. Both have1916unique incompletepairs, balanced perarm;8prior valid results retained, preflight excluded.

Packing6 is user-authorized direct full execution following passing packing4 and conservative6×10.92GB per-process reserved upper bound, not a claim of measured packing6. Prior maxinput2819/full8192 capacity and43.16GB packing4 peaks remain evidence. Approximately65.5GB reserved plus contexts on85.09GB card; hostRAM640GB for48models. No packing7. Failure preserves completedpairs and retries only invalid/missing after diagnosis.

Based on21.98tokens/s/card observed packing4 including startup: average2048–8192 outputtokens implies~99–397GPUh/~6.2–24.8h across16cards before queue/imbalance/runtime differences. Packing6 actual throughput unknown. Each job has36h program deadline (combinedmax576GPUh plus platform overhead); this is a stop ceiling, not predicted spend. No repeated canary or matrix expansion. User-approved16full replaces earlier96pair proposal.

One background observer for both jobs, full3600s cadence, exactexecutor01a19b92-06a7-77c0-8653-d58f961f6915/planning01a19b71-a6dc-7bb1-aaba-c3e385861a4c. On failure notify executor; on bothterminal completion pause observation/resume executor and awaitack. Independently verify final3832+8coverage/raw/diagnostics/cost before GATE_C_FINAL_AUDIT, noGateD/gold. Host sleep pauses checks.
