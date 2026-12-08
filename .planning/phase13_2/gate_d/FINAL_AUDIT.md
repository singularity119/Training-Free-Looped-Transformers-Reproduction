# GATE_D_FINAL_AUDIT

Project/phase: LoopScope / 13-2. Gate: D. Result: AUDIT_REQUESTED.
Executor: 01a1e648-4e86-7773-a110-e3606c09f92f.
Planning recipient: 01a1e477-3590-7042-ae01-13cb36a554ea.

Starting repository `/Users/singularity/Desktop/tflt_digai/tflt`, branch `loopscope`, commit `ac4c464f87d0c28abda9cbc479787006b33ea44e`.
Final commit `873dd416fdb9c61ef431132e09b7934e436b2448`, same branch, no push. Single-purpose commit contains only six new Gate D files: aggregation.py, selector.py, run_selection.py, plot_selection.py, and their two targeted test modules.

Existing tracked dirty preserved: `.planning/README.md`, `.planning/phase11/loopscope_phase11_control.md`, `AGENTS.md`, `PROJECT_MEMORY.md`; existing untracked historical phase folders/assets retained. Gate D machine artifacts and report/figures remain untracked/generated. No modification to C evidence, shared selector rules, old runtime, control/contract or historical experiment files.

## Decision-critical result

All four groups' primary combined P0/Panswer results are `ABSTAIN_NO_V3_ELIGIBLE`. Within-group common and four-group-common345 repeat that conclusion: 24/24 combined objects have no eligible candidates. Not a frequency-threshold failure. No published main window; legal scientific abstention does not itself constitute engineering failure.

P0 full coverage366 each; Panswer native_eager351/fused_eager358/native_sdpa355/fused_sdpa356. Common345 = MMLU66 + BBH20 + GPQA9 + LogiQA250. No empty fixed stratum in the actual analyzed views. The main MMLU P0 selects [10,14) across all groups; native Panswer selects [14,18) on original coverage, but native_eager loses eligibility on common66. These are explanatory benchmark results, not replacement primary windows. All intervals and comparisons remain outcome-blind.

120 analysis objects ×9 candidates =1080 candidate rows; 80 paired contrasts; 20 main +45 supplemental figures, each PNG/PDF (130 export files verified present). All source data retained. Analysis used only existing C H/KL scalars, no probability or inference recomputation.

## Commands and verification

From repo root:

```sh
PYTHONPATH=src /Users/singularity/.agents/skill-runtime/venv/bin/python -m unittest discover -s tests -p 'test_phase13_2_selector.py'
PYTHONPATH=src /Users/singularity/.agents/skill-runtime/venv/bin/python -m unittest discover -s tests -p 'test_phase13_2_aggregation.py'
git diff --check
```

Exit0: 5 selector tests +2 aggregation tests. Covers half-open boundary domain, analytic common turn, tau ties, fixed-SE max-t arithmetic, frequency boundary, invalid numeric input, hierarchical weighting, exact canonical PRNG traversal/shared channels and empty-stratum no-reweight behavior. Full production command is in README.md; exit0 with120 records/common345. No C test suite rerun.

Read-only independent numerical review reconstructed native_eager's366 C records through a separate fsum hierarchical calculation: all five P0 trajectories match source-data exactly (max absolute difference0); 45 candidate rate/Q calculations match exactly, tau mismatches0. Combined point admission fails all9 before bootstrap: start10 has tau13 versus12, other starts have G_K<0. Independently reconstructed MMLU P0 [10,14) has G_H=.09165029163262206, G_K=.019427190656163607, tau13, Q_H=.697980010223084, Q_K=.8275071268252371. Stored positive LCB and frequency1 were inspected without rerunning bootstrap. Three bounded implementation helpers used; no helper held Gate, Git integration or terminal authority.

Actual visual QA: main/native_eager__combined.png, main/native_eager__mmlu_pro.png, within_common/native_eager__gpqa_main.png, global_common/fused_sdpa__combined.png, paired_overlay/combined.png. Covers main/selected/ABSTAIN/small-denominator/common/overlay layouts; labels, uncertainty shading, attention stripes and endpoints legible.

## Paths and limitations

- Machine entry: `.planning/phase13_2/gate_d/README.md`; results in `analysis_v1/`.
- Human report: `/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gate_d_四组选窗比较.md`.
- Figures/source data: `/Users/singularity/Desktop/tflt_digai/资产/figures/phase13_2/gate_d_v1/`.
- Run metadata records starting HEAD because production ran with newly added dedicated files before the final commit; final unchanged analysis source is the commit above.
- GPQA small/exploratory; common-set analyses condition on answer observability. Pointwise intervals do not control across-boundary/window multiplicity. Generated-context differences are not fixed-context kernel equivalence tests. Wall-time differences cannot establish speed causality.
- The generic consume reporting path would omit a nonestimable object if a future input had empty strata; current frozen views have none and all120 results exist. The aggregation correctly marks empty strata and never reweights. No scientific result depends on that unused output branch.

Recommendation: planning adjudicates the legal double-ABSTAIN branch before any formal outcome. Report proposes only an optional separately authorized exploratory matrix bounded to one implementation and one/two predefined windows (3/5 configurations), not a selected kernel, matrix or execution authorization.

No GPU/SSH/push/formal gold/outcome access; no Gate E action. Request planning acceptance under the frozen rule; executor does not issue PASS.
