# GATE_G_FINAL_AUDIT

Project/phase: LoopScope Phase13. Gate: G. Result: AUDIT_REQUESTED.
Executor: 01a1b6d8-db6b-78e1-8839-65a4d1e6f1ba. Planning recipient: 01a19b71-a6dc-7bb1-aaba-c3e385861a4c.

Authorized starting and final branch/commit: loopscope / 014cb577e387fde976bf9b649d066f3577686c9b. Existing five tracked dirty files unchanged; no commit/push/reset/stash. New files only under this fresh Gate evidence directory and outer report directories. Canonical complete scoring is scoring_r2; canonical report is `/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_retest_score_20261108_gate_g_r2/REPORT.md`.

## Results (each N=448)

|group|C|W|U|ACC %|
|---|---:|---:|---:|---:|
|Native|228|171|49|50.89|
|LoopK2|243|184|21|54.24|
|C2|242|184|22|54.02|
|A|238|191|19|53.12|
|B|245|185|18|54.69|
|B-MN|239|194|15|53.35|
|K2_fixed_t0_lambda0.1|232|196|20|51.79|
|K2_fixed_t0_lambda0.5|238|188|22|53.12|
|K2_fixed_t0_lambda0.9|246|185|17|54.91|
|K2_current_t_lambda0.1|245|186|17|54.69|
|K2_current_t_lambda0.9|235|190|23|52.46|
|LoopK3|239|185|24|53.35|
|K3_fixed_t0_lambda0.1|231|200|17|51.56|
|K3_fixed_t0_lambda0.5|243|189|16|54.24|
|F3|240|192|16|53.57|
|K3_current_t_lambda0.1|234|203|11|52.23|
|K3_current_t_lambda0.5|244|192|12|54.46|
|K3_current_t_lambda0.9|240|194|14|53.57|

Key paired gain/loss: C2−LoopK2 40/41 (−1, −0.2232pp); A−C2 33/37 (−4, −0.8929pp); B−C2 34/31 (+3,+0.6696pp); B−B-MN 51/45 (+6,+1.3393pp); B-MN−C2 38/41 (−3,−0.6696pp). Highest point estimate K2 fixed-t0 λ0.9 is +3 answers over LoopK2; K3 current-t λ0.5 is +5 over LoopK3. Descriptive only, no significance claims; unresolved bounds can change ranking.

## Extraction, seal and validation

8064 unique canonical formal4 raw pairs; no old prompt predictions reused. Automatic7578; all486 unsafe/truncated cases reviewed in three disjoint sanitized subagent views. Semantic review recovered133 answers (42C/91W), retained353U. All462 truncated retained:34C/75W/353U. All24 EOS review cases resolved (8C/16W). Five pre-gold candidate-to-U amendments preserve initial reviews and reasons. Executor integrated coverage/support and examined recovered/edge cases; no claim of human-by-human reading all8064 complete outputs.

Prediction seal 2026-11-08 00:40:21 Beijing. First gold read strictly afterwards in failed verifier call; exact first-access timestamp was not persisted, disclosed rather than reconstructed. Successful gold association/CSV independent recount at00:42:12. Full448 original shuffle20261008 matches D11 gold permutation; actual choices/question/labels/source_index match restored original pool. Seal and report-copy predictions compare exactly equal. 18×448 identity closure, C/W/U sums,21 paired gain/loss identities and189 3×3 cells validated; independent saved CSV recount agrees.

Commands: `python3 .planning/phase13/gpqa_retest_score_20261108/20261108_gate_g/extract.py` exit0 (4 synthetic assertions); same prefix `seal.py` exit0; `score.py` final invocation exit0. `python3 -m py_compile` three scripts exit0. Final read-only CSV/seal check exit0. Git branch/HEAD/status and protected-core diff checks exit0. Detailed execution and repair evidence: PROVENANCE.md, ENGINEERING_REPAIRS.md, seal.json, scoring_r2/gold_join.json, scoring_r2/verification.json.

Deviations/engineering repairs: explicit source UTF-8 declaration after direct-interpreter diagnostics; corrected verifier assumption about displayed indices (they index already-shuffled choices, not source permutation); CSV field union fixed for manual-only review_reason. Failed export preserved in root scored_rows.jsonl and outer no-r2 directory marked incomplete; complete result in fresh r2. None changes predictions/science/gold. Historical gold/results previously viewed by others; not a new independent blind experiment. Model revision remains UNVERIFIED_OSS_COPY.

## Delivery

Outer r2 report includes all18 N/C/W/U/ACC/unresolved bounds/truncation, Native and matchedLoop differences,21 gain/loss comparisons, source sensitivity and limitations. Files: REPORT.md, summary.csv, paired.csv, paired_3x3.csv, per_question.csv (8064), predictions_sealed.jsonl. Full raw paths/support offsets/review reasons included. Machine JSONL and receipts remain in this evidence directory.

No GPU/cloud/SSH/OSS writes, external model API, new inference, raw edits, old result edits, push or external report publishing. Gate F acquisition verification reused. Protected core unchanged. No self-PASS or next Gate.

Decision requested: planning PASS / PASS_WITH_FIXES / BLOCK after lightweight acceptance, then return readable results to original Gate F chat 01a1a5b4-5753-7d22-b9a4-3595933fa33e. Keep chats unarchived.
