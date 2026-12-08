# GATE_J_FINAL_AUDIT

Result: AUDIT_REQUESTED
Delivery: TERMINAL_DELIVERY_UNCONFIRMED
Executor: 01a1c445-0574-7272-b4f3-9e44668659b1
Planning: 01a19b71-a6dc-7bb1-aaba-c3e385861a4c

Gate J LogiQA256 + four BBH64, all18 configurations, completed acquisition,
gold-free final-choice v1 extraction/seal, and descriptive scoring.
Frozen old OSS Qwen3-4B-Instruct-2507 remains UNVERIFIED_OSS_COPY. BF16, greedy,
8192, batch1 and original prompts/input token IDs verified against raw records.
Torch2.3.1+cu121, CUDA12.1, Transformers4.51.3 verified per worker environment.
Runtime prefill/cache/decode/layer-call evidence verified on each valid output.

Final valid union: formal1_20261110150825 (3308) + repair2_20261110174044 (3072)
+ repair5_20261116165644 (2836) =9216 unique pairs, no overlap or missing.
All18 groups have512 rows, each with LogiQA256 and each BBH task64.
One historical empty formal1 record preserved, excluded and replaced by recovery.

Final task5086906/job4502647 ran17:12:13–19:50:18 Beijing2026-11-16,
8 A100 on a100_agi_large_32, hxt-tflt packaging branch, mounted local-upload runtime.
User terminated prior job4502573; STOPPED verified before this submission.
Earlier failures were shared Jindo mkdir races (fixed single-writer ancestors),
then missing hxt packaging branch. Successful runtime was retained; last launcher
changed only to single-node48-worker routing, CPU-checked for all2836 unique pairs.

Prediction seal11:58:01UTC precedes gold join11:58:29UTC.9030 automatic results,
186 anonymous semantic reviews covering147 distinct full outputs, plus7 additional
terminal-context checks of automatic results. This is whole-text programmatic
screening plus terminal-context semantic review, not word-by-word manual reading
of all outputs.12 truncated,11 U. Exact duplicate text decisions consistent.
No gold or old predictions used for extraction. No new significance family.
C/W/U fixed denominators, Native and same-K Loop paired gain/loss in report CSVs.
108 aggregate scope/config rows independently recomputed from per-question CSV.

Commands (all exit0): verify_union.py; extract_prepare.py; seal_predictions.py;
score_sealed.py; independent CSV count/identity/CWU reaggregation. Gold-free
extraction first-pass omitted LogiQA options from its separate panel field;
fixed before any sealing or gold access. Intermediate material never scored.

Evidence: verification/coverage.json, raw_mapping.json, private.json,
automatic.json, blind_review.jsonl, review_unique.json, review_choices*.json,
supplement_flags.json, supplement_decisions.json, seal.json, gold_join.json.
Canonical report directory:
/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/logiqa_bbh18_20261110/
Files: REPORT.md, summary.csv, paired.csv, per_question.csv, predictions_sealed.jsonl.

Current checkout loopscope HEAD8865d6c92d788ab76cbea030b9fde533c8fea14b;
frozen submitted source lineage remains014cb577e387fde976bf9b649d066f3577686c9b
+ Gate I runtime + Gate J input-only adapter. Checkout has existing dirty changes;
this execution did not push or change branches. No model download, HPC, cloud
deletion, old asset overwrite, additional GPU job, or next-Gate execution.

Decision requested: planning PASS / PASS_WITH_FIXES / BLOCK based on these artifacts.
The currently available cross-chat tool requires direct human authorization to
message the destination; the local handoff alone is not used as that authorization.
Local terminal packet delivered to the user; cross-chat delivery is unconfirmed.
