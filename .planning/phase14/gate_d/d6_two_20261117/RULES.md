# Phase14 three-group GPQA two-parser reanalysis

User request, 2026-11-17: apply Phase13 semantic_final_choice_v1 and exact_final_line_v1 separately to CE/SP/FROB existing GPQA outputs. No inference rerun.

Binding definition: /Users/singularity/Desktop/tflt_digai/资产/memory/最终答案解析方式_v1.md. Frozen automatic and exact-line implementation copied verbatim from .planning/phase13/mmlupro_two_parser_20261116/parsers.py. Automatic uncertainty is pending semantic review, not final U. All truncated cases receive anonymous, gold-free semantic review. Review sees opaque ID, actual displayed choices, full completion and truncation; no question or gold. The current explicit semantic-method request authorizes this review in place of the original generation-stage agent raw-text restriction. Review must identify expressed commitment, never solve the question.

Three groups share 448 identities, full original outputs, original/evaluation budget 8192. No token truncation, format rewriting, gold-based parser selection, or modification of earlier reports/outputs. Each method has N=448, C+W+U=N, ACC=C/N. Predictions and evidence for both methods sealed before gold association; post-hoc analysis, not independent blind experiment.

First CPU submission received success=false/errorCode=1008 and no task receipt. No cloud resubmission. Local read-only CPU script streams OSS inputs and raw records in memory; writes only anonymous review cases, extraction evidence and aggregate scoring. No model access or inference. A script-task-monitor observer tracks the local parser process. Its first event was a JSONL reader error caused by Python splitlines treating Unicode separators inside JSON strings as row boundaries; fixed to split only on LF. No cloud task was retried.

Evidence: original immutable raw paths in initial_predictions.jsonl, package/parsers.py, local-prepare.json, prepare_summary.json, anonymous review evidence, sealed_predictions.jsonl and seal.json, aggregate summary. No new content hashes.
