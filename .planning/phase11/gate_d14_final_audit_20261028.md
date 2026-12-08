# GATE_D14_FINAL_AUDIT

Executor: 01a1772d-3157-7f50-bcd9-c8313b4a9c0c/local. Planning: 01a15d9c-ee8b-7502-97b2-a40f732e00f5/local.

Current task4986609/model4418484/fission21243770/backend tj20261027163853-de995f09 is COMPLETED (2026-10-27 16:49:27–23:53:18 China). Current producer820c8001508baf5f3819cd65c24e388dad4c5368; reused producer835371d0f48f9a17ae588e07cd52248af4c4f67e. Root oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/packed2-h20agi-20261027T083735Z/ . Quota h20_agi_large, normal H20-8x8cards, packing2/sixteen independent batch1 model processes. No new jobs, regeneration, science changes, or next Gate.

## Complete output and information-boundary verification

- Independently reread all1344 raw record/telemetry bundles in memory, validate canonical identity/options/seed/full original job binding and source, token decode/counts/EOS/32768 lifecycle, whole-output S2 and diagnostic final span, all prefill/decode/cache/loop counters. Each cell448, unique cell/index1344, missing/duplicate0. New shard RAW_COMPLETE summaries and original command_args match.
- Reused610 (Native448/C2162) remain in original source roots/bindings. New734 (C2286/F3448). No overlap or successful record regeneration. Both gold-free input pools' rows/identity match, without persisting the source question pool or GT locally.
- Exact OSS tokenizer.json + Qwen2 cleanup=false + tokenizers0.21.4 used for full independent decode. All reconstructed compact predictions exactly equal the original pre-gold closure. No weights fetched. Model/tokenizer actual revision remains UNVERIFIED_OSS_COPY.
- Closure2026-10-27T15:52:05.168963Z; gold-read receipt15:52:51.691394Z: full prediction closure precedes gold by46.52s. Local GT not downloaded/rejoined. Frozen cloud correct counts and paired-bootstrap CIs retained; lifecycle/token aggregates and exact McNemar/Holm independently recomputed. Critical local verifier/parser/statistics code directly compared to immutable820c800 source bytes.

## Frozen whole-output S2 results

| Method | Correct/448 | Accuracy | Delta Native | Holm2 p | Nominal95% paired bootstrap CI |
|---|---:|---:|---:|---:|---|
| Native | 266/448 | 59.375% | 0 | — | — |
| current_t K2 lambda0.5 | 257/448 | 57.3661% | -2.0089pp | 0.724064 | [-5.8036,+1.7857]pp |
| fixed_t0 K3 lambda0.9 | 266/448 | 59.375% | 0pp | 1 | [-3.7946,+3.7946]pp |

C2 wrong→right34/right→wrong43; F337/37. Both CIs include zero. No positive relative gain in this32768 panel; neither equivalence nor significant negative effect established. Bootstrap10000/seed20261018, family2 Holm on McNemar only, CIs nominal.

Original D10/8192 whole-S2 was164/188/186 correct,36.6071/41.9643/41.5179%, C2/F3 gains+5.3571/+4.9107pp (both Holm p0.00534087). Old positive gains are not retained in32768 point estimates. Cross-length interaction was NOT tested; do not infer significant gain change merely from old-significant/new-not-significant.

## Completion and resource observations

EOS448/447/448; length limit0/1/0; unclosed thinking0/2/2; empty final0/2/2; S2 no-match9/10/8 and conflict2/1/2. Full448 denominators retain parser failures. Mean tokens8894.23/7566.43/7493.82; max30287/32768/26179. New packing2 scope itself includes C2 max32768 and F3max26179. Original8192 length limits226/178/186 and unclosed201/144/156; cannot separate truncation/format recovery/reasoning causes from aggregates alone.

Packed formal GPU sampler186368 rows/eight H20s: per-card total97871MiB, maximum combined memory64.6904GiB. Current allocated runtime7h03m51s gives approximately56.51 allocated GPUh for this attempt only. Summed question worker-hours27.15/43.33/53.76 are process latencies, NOT physical GPUh and NOT an unbiased packing speed comparison across reused packing1/newpacking2. Fewer generated tokens alone do not establish lower cost/faster runtime. No current-attempt failure metadata or OOM observed; this is observed batch capacity, not universal capacity.

## Scope and deliverables

Same448-item exploratory configuration selection and UNVERIFIED_OSS_COPY provenance limitations remain. Original whole-generated-output S2 only; final_text diagnostic. D13-final-choice-v1.0 blind unified rescoring remains separately planning-owned and was not performed. No GT-driven parser changes. Planning alone decides Gate PASS/PASS_WITH_FIXES/BLOCK.

User report: /Users/singularity/Desktop/tflt_digai/资产/报告/phase11/gate-d14-thinking2507-32768-20261028/结果解读.md . Same directory includes comparison.csv, analysis-32768.json, analysis-8192.json, predictions-no-gold.jsonl, raw-output-oss-manifest.json, independent-full-output-verification.json, statistics-verification.json, observed-packed-gpu-memory.json, summary.json. Raw texts/tokens remain at the indexed original OSS paths.

Machine verification: .planning/phase11/gate_d14_bundle_packed2_h20agi_20261027/independent-terminal-20261028T013253Z/ . Monitor was first PAUSED then DELETED with tool confirmations retained in terminal-monitor-pause-20261028.json and terminal-monitor-delete-20261028.json. Planning relay independently resumed this exact executor after monitor turn ended. No monitor recreated.

This is the executor's sole terminal audit packet; delivery confirmation is retained separately after sending to planning.
