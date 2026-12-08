# Gate E preparation evidence and deferred execution

COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
EXECUTOR=01a1a597-cd74-79a2-89e9-2cff7647306e
PLANNING=01a19b71-a6dc-7bb1-aaba-c3e385861a4c
EVENT=GPQA_RETEST_PREPARATION_FINAL
RESULT=AUDIT_REQUESTED
SUBMISSION_AUTHORIZED=false

## Changes

All implementation files are NEW; no existing runtime, protected core, historical dirty, input, raw, parser, score or report was modified.

- `src/tflt/loopscope/phase13_gpqa_retest.py`: exact contract, input projection, routing, generation, grouped persistence and coverage closure.
- `scripts/loopscope/phase13_gpqa_retest_worker.py`: one visible A100/model per worker, exact snapshot receipt check, runtime profile and environment, per-question raw.
- `scripts/loopscope/phase13_gpqa_retest_start.py`: default CPU inspect, explicit future execute, group-major sharding, two waves with first-wave completeness barrier.
- `scripts/loopscope/phase13_gpqa_retest_bootstrap.py`: mounted regular-file code tree, explicit isolated interpreter, bounded subprocess lifetime. No Python3.10 tar-filter assumption.
- `tests/test_phase13_gpqa_retest.py`: eight focused contract/route/prompt/BF16/lifecycle/output tests.
- This preparation directory: previews, environment scripts and metadata, evidence. Human report is outside repo at `资产/报告/phase13/gpqa_retest_preparation_20261104/REPORT.md`.

Source base is `loopscope@014cb577e387fde976bf9b649d066f3577686c9b` plus these uncommitted additions. Future deployment must stage the reviewed current source tree plus necessary existing dependencies; bootstrap Git route is not proof these additions were pushed. Preserve current dirty `src/tflt/__init__.py` lazy-import behavior when packaging required runtime; do not silently reset it or include unrelated scoring changes. No current commit/push/staging was performed.

## Verification commands (all exit 0 unless explicitly noted)

Run from `/Users/singularity/Desktop/tflt_digai/tflt`:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p test_phase13_gpqa_retest.py -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src '/Users/singularity/Desktop/yf_qwen3.5_0.8b_pretrain/production/实验/星云共有字段修复验证_20261013_112309/venv/bin/python' -m unittest discover -s tests -p test_phase13_gpqa_retest.py -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/loopscope/phase13_gpqa_retest_start.py --config .planning/phase13/gpqa_retest_20261104/preparation/local_inspect.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/loopscope/phase13_gpqa_retest_start.py --help
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/loopscope/phase13_gpqa_retest_worker.py --help
bash -n .planning/phase13/gpqa_retest_20261104/preparation/environment/setup_cu121.sh .planning/phase13/gpqa_retest_20261104/preparation/environment/setup_cu128_fallback.sh
git diff --check
```

System Python: 6 pass/2 tensor skips. Existing Torch2.8.0 CPU environment: 8/8 pass. AST parsing of all five new Python files and JSON parsing of preparation configurations passed. Protected-core `git diff` is empty; historical tracked dirty list is unchanged from admission.

An additional CPU-only random-Qwen3 generate probe passed all18 groups on Transformers4.51.3: vocab128, hidden16, intermediate32, layers20, heads2, KVheads2, head_dim8, BF16, torch seed7, input `[10,11,12,13]`, limit3, one CPU thread. Each group had one prefill/two decode forwards; layer counts match1/3/4. It used existing4.51.3 site-packages from `资产/数据/phase12/gate_b_20261026T1040Z/venv/lib/python3.12/site-packages` after preloading NumPy/Torch/accelerate from the existing CPU venv. Initial mixed-site import failed (exit1) before model execution; preloading the existing dependency set resolved it (exit0), no installation. This is local test setup only, not the proposed CUDA environment or fallback evidence. Model weights/tokenizer were not downloaded.

## Frozen input and label boundary

Only the existing gold-free `资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json` was read:448 identities in source order0..447, source revision56686c06f5e19865c153de0fdb11be3890014df7. Retest copies question/choices/identity only and renders the new prompt; old prompt/token IDs are not reused. Actual native tokenizer projection is deferred until exact snapshot acquisition. No reshuffle or source permutation reconstruction. Historical original mapping reference: `phase11-gate-a-20261008T094044Z/gpqa_main-prepared/sealed/gpqa_main-gold.jsonl`, relative to historical input artifact; this path was NOT opened and is not passed to worker code.

## Deferred run sequence (requires new explicit authorization)

1. Acquire fresh exact-revision snapshot via `environment/acquire_exact_model.py`; it generates a completed provenance receipt only after successful exact-revision download and inventory/size/index closure. Mount and recheck files against receipt. Do not relabel the old OSS copy.
2. Stage reviewed regular-file runtime tree, prompt/manifest, existing gold-free pool, setup script, bootstrap and concrete runtime config into a new run root. Replace all placeholders. Verify current demand10923, identity557030, quota16, official image and mounts read-only before submission. Existing platform route/benchmark are historical supported candidates, not newly validated permissions.
3. If explicitly authorized, submit one8-A100 job with accurate Chinese `model_task_desc`. Initial preflight defaults to one active GPU/one worker, nine family representatives,64 generated tokens,1700s including environment setup. Exact interpreter is selected by bootstrap; no global package replacement.
4. Preserve actual image/startup/driver/library/model/cache/layer/raw evidence. Failure of cu121 must have concrete diagnosis and bounded repair before choosing authorized cu128 fallback. All18 groups use one final runtime. A CPU import failure on this Mac does not meet fallback criteria.
5. Validate representative long-input/long-generation packing2 then4,6 only if safe. `max_new_tokens=8192` can be used for a bounded resource probe, but early EOS may still fail to represent upper-tail memory; report the limitation, do not infer long-generation safety from64-token evidence. Each worker remains batch1 with independent model/tensors. Record device-wide memory as well as worker allocated/reserved peaks.
6. After successful same-path preflight/packing and formal authorization, use fresh formal output root, mode=formal, max_new_tokens8192, active_gpu_indices0..7, measured packing, and actual preflight_evidence/packing_evidence references. Formal config validation requires these references. Run all six wave1 groups to448 and seal before12 wave2 groups. No result-based panel selection.
7. On failure, preserve the attempt, compute missing/invalid source_index/group pairs from coverage, launch only those pairs with fresh attempt IDs, then call `seal_group` with the explicit ordered attempt list. The worker accepts `--pairs`; first valid record in attempt order is canonical, never answer quality. Coordinator does not automatically resubmit. A complete group is not resealed or overwritten. Truncated/parse-failed outputs remain valid acquisition records, not retry candidates.
8. Acquisition leaves parsing status DEFERRED_TO_SCORING_GATE. All18 raw closures go to planning; only a later authorized scoringGate may access gold and publish predictions/scores. Future monitor is one executor-owned background script, healthy state quiet, exceptions/completion wake exact executor, never automatic resubmission; no monitor is started without jobs.

## Remaining conditions / requested acceptance

Accept this Gate as implementation/preparation only, including explicit pending exact model acquisition,448 actual tokenizer projections, cloud staging, live quota/permissions, actual official runtime, GPU preflight and representative packing. No ready-to-launch claim is made while these remain unresolved. See `environment/READINESS.md` for cost method and metadata. No cloud task, GPU, SSH/HPC, push or scoring occurred. Terminal must be delivered to exact planning thread and delivery receipt retained; executor does not issue its own PASS.
