# Gate G canonical evidence

Canonical scoring output: `scoring_r2/` (score.py exit 0). Human report: `/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_retest_score_20261108_gate_g_r2/REPORT.md`.

`predictions_sealed.jsonl` and `seal.json` are the pre-gold prediction set. `reviews_0/1/2.jsonl` retain initial semantic reviews; matching `_amendments.jsonl` contain five pre-gold changes to U integrated by seal.py. `blind_review_0/1/2.jsonl` are sanitized views. `scored_rows.jsonl` at this directory root is a preserved intermediate from the incomplete CSV export; use `scoring_r2/scored_rows.jsonl` for the completed result. No prediction changed after seal.

Validation: extraction four synthetic assertions, 8064 unique pairs, 18 groups same448 identities, 462 truncated retained, all 486 review IDs/support substrings checked, original shuffle replay and actual choices aligned, C/W/U and 21 paired gain/loss identities, independent CSV recount. See `scoring_r2/verification.json` and `gold_join.json`; source timestamp limitation and engineering errors are disclosed in ENGINEERING_REPAIRS.md.
