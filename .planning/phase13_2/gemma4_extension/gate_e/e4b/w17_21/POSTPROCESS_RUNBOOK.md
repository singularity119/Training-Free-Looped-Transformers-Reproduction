# E4B [17,21) downstream execution

Run from this directory. All commands are local; no inference/retry/submission is performed.

1. After complete actual readback, run `python3 validate_readback.py`. This creates gold-free `results_v1/predictions_pending.jsonl`, `anonymous_review.jsonl`, and coverage evidence. It is owned by the executor and uses the worker validator.
2. Review every anonymous item in full against actual options under the frozen semantic contract. Store JSON mappings from review_id to prediction/reason/evidence. Evidence format: `chars[start:end]: exact snippet`. Do not read gold or reuse Qwen/other-window decisions. Multiple decision files are accepted, with exact set and no duplicates required.
3. Seal: `python3 postprocess.py seal --decisions results_v1/review_decisions_0.json results_v1/review_decisions_1.json`. Supply all actual review files (any number), not a fixed shard count. If anonymous_review is empty, run `python3 postprocess.py seal`.
4. Only after seal success and authorized gold access: `python3 postprocess.py score --gold-sources gold_sources.json`. The path map reuses the original Gate E sources and conversion rules, including GPQA deterministic shuffle validation. This preparation wrote paths only and did not open these gold files. The score command checks exact members, legal domains, parser/model/window and no-pending seal before opening gold. An access marker records the ordering. Never modify sealed predictions after gold access.
5. After obtaining actual receipt/runtime audit files, run:

```sh
python3 postprocess.py report --receipt attempt01/receipt.json --runtime-evidence attempt01/runtime_audit.json results_v1/coverage.json --output /Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gemma4_extension/gate_e/e4b/w17_21
```

Use the actual receipt and runtime evidence paths if their filenames differ. Report requires explicit existing JSON files and includes their contents verbatim with paths, preserving statuses. It does not synthesize completion, packing, GPU, OOM, version, or job claims. The actual runtime audit should include those observed details and source-package provenance. A scheduler receipt alone is not terminal/runtime/coverage proof. Saved score summaries are independently recounted before report creation. Report output must be a new directory; existing artifacts are never overwritten. `--manifest` and `--results` overrides precede the subcommand when working with a fresh recovery directory.

`test_postprocess.py` uses a temporary synthetic four-benchmark panel with 18 configurations (72 pairs), synthetic gold and synthetic receipt; all are removed at exit. It verifies pre-seal access blocking and the complete seal/join/score/report path, including absence of historical Qwen conclusions. No actual predictions, gold, scores or report are produced by this test.
