# Phase 12 Gate E c1 PARTIAL_INTERIM

This sidecar implements the explicit user-requested interim unsealing exception.
The control and Gate E handoff remain the authority. It does not authorize C
inference changes, a phase full seal, final statistics, or another Gate.

The fixed population is the 16,123 successful c1 pairs in
`.planning/phase12/gate_c_recovery_c1_20261027_r1/successful_pairs.json`.
`phase12_partial_score.py seal` reads the old 16 c1 OSS record files, checks exact
membership and canonical inference identity, preserves the existing extraction,
then writes `blind_partial_seal.jsonl` and `partial_seal_receipt.json`.
It never reads gold. A full phase seal is explicitly false.

Only after this receipt exists may `score` open the published gold files. It joins
the full identity, calls the unchanged `phase12_scoring.score`, and leaves every
extraction/verification failure in the denominator. Math scoring retains its
spawn child and 15-second outer timeout. Outer concurrency uses separate spawn
processes so each worker invokes the scorer from its main thread.

Actual evidence is under
`.planning/phase12/gate_e_c1_partial_20261027T0215Z/`; actual outputs are outside
the clone at `../资产/报告/phase12/gate_e_c1_partial_20261027T0215Z/`.
The directory name is an attempt label; receipt timestamps record actual events.
The CPU interpreter is
`../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python`.
All commands use `PYTHONPATH=src` from the dedicated `loopscope` clone.

The first scoring attempt failed before scoring because the sidecar incorrectly
expected benchmark/task fields in the gold schema. The second threaded attempt
failed at multiprocessing child close; its 7,929 written results remain intact.
The r3 command uses `--attempt r3 --workers 4 --resume-scores <old-output>`.
Each saved result must match every sealed field and source target. It reuses all
written results, including failed predictions, and only scores unwritten pairs.
Each attempt gets a fresh output filename; failed attempts are preserved.

`phase12_partial_report.py` reads the complete r3 scores and creates the Chinese
report, accuracy/status tables, all 27 BBH task coverage rows, four prespecified
descriptive paired comparisons per benchmark, and per-question score evidence.
BBH deltas use each comparison's identity intersection. It computes no BBH macro,
CI, p-value, Holm correction, or cross-benchmark aggregate accuracy.

LogiQA's frozen format is a standalone `Answer: (X)` line. Bare `Answer: X`
payloads remain format failures; their count is diagnostic only. There is no
gold-aware extraction repair. All five arms and all signs of differences are
reported. C2 continuation must remain unaffected by this interim information.
