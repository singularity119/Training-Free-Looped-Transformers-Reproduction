# Gate D evidence index

Executor: 01a1e648-4e86-7773-a110-e3606c09f92f. Planning: 01a1e477-3590-7042-ae01-13cb36a554ea.

Status: analysis completed; planning acceptance requested. All four groups and both positions have ABSTAIN_NO_V3_ELIGIBLE for combined primary selection; within-group and global-common views agree.

- `analysis_v1/selections.json`: 120 analysis objects, each 9 frozen candidates, per-tau fits, rates/LCBs, ranks, frequencies, decision and bootstrap winner lists.
- `analysis_v1/curve_source_data.json`: 120 point curves and pointwise 95% intervals.
- `analysis_v1/paired_contrasts.json`: 80 paired position/policy/backend contrasts using identical draws.
- `analysis_v1/coverage.json`, `membership.json`: scalar projection membership and coverage; global common345.
- `analysis_v1/figure_manifest.json`: 20 main and45 supplemental figures, each PNG/PDF.
- `analysis_v1/run_metadata.json`: frozen analysis parameters and starting repository revision. Analysis ran with the dedicated newly added source files before their final commit; final source revision is recorded in FINAL_AUDIT.md.
- Human report: `/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gate_d_四组选窗比较.md`.
- Figures and source data: `/Users/singularity/Desktop/tflt_digai/资产/figures/phase13_2/gate_d_v1/`.

Command (from repository root):

```sh
PYTHONPATH=src /Users/singularity/.agents/skill-runtime/venv/bin/python scripts/loopscope/phase13_2/run_selection.py --repo /Users/singularity/Desktop/tflt_digai/tflt --output /Users/singularity/Desktop/tflt_digai/tflt/.planning/phase13_2/gate_d/analysis_v1 --figures /Users/singularity/Desktop/tflt_digai/资产/figures/phase13_2/gate_d_v1
```

Output directory must be fresh on reproduction. This command reads existing C scalars only. It neither invokes inference nor accesses formal data/outcomes. Pure mathematical helpers are imported from the historical phase6 module without invoking its data loading or digest code.
