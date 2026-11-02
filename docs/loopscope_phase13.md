# Phase13 local filters

Gate B supplies a local implementation, not a GPU validation or accuracy result.
The frozen recipe and execution permissions remain in `.planning/phase13/`.

`phase13_runtime.py` implements A (gap-limited rank one), B (full-spectrum
threshold, gamma=1), and B-MN (own-current-residual counterfactual B norm).
The target is the last attention-valid, non-special, non-pad prompt row, then
the current decode row. Each question fits its own t0/t1 bank during prefill;
decode uses those frozen directions and coefficients. Other rows stay exact.
FP32 reduced SVD uses `gesvd` on CUDA and the CPU default backend locally.
The final row is cast to its incoming dtype before being returned to Euler h=.5.

C2 delegates intervention to the unchanged Phase11 current-t runtime, including
its zero-energy error. Its separate diagnostic SVD adds two prefill fits per
question. LoopK2 observes spectra without changing delta. Native has no residual
callback and reports no loop trajectory. This diagnostic overhead is included in
worker elapsed time and must be distinguished from algorithm-only timing.

Every loop question stores two prefill scalar records. The 48 frozen detailed
identities additionally store before/actual-after-cast spectra, top1 absolute
cosine and rank-r head principal angles (B active rank, otherwise rank1). Zero or
near-tied boundaries report undefined values using 32*FP32-epsilon relative
diagnostic tolerance; this tolerance never changes the filter. Decode stores
only counts, sums and maxima by t, no vectors or per-token spectral refitting.
The same 48 identities also report `cross_step_t0_t1`: absolute top1 cosine and
head principal angles between their two unmodified prefill residual fits. All
loop arms use t0's gamma1 active rank as the fixed comparison rank, and record
both steps' active ranks. Undefined boundaries at either step remain null.
This is distinct from each step's before/after `detail`. Temporary full t0
directions are released after the comparison and on question exit.
B-MN reports its FP32 counterfactual and matched norms separately from the
actual post-cast norm. W→R/R→W belongs to later gold-authorized scoring.

CPU-only inspection (no torch/model required):

```sh
PYTHONPATH=src python3 scripts/loopscope/phase13_worker.py \
  --panel .planning/phase13/gate_a/panel.jsonl
```

The runner preserves 640 identities, 48 detailed identities and all six arms
(3840 pairs), with deterministic pair sharding. It uses the unchanged native
chat renderer, cache lifecycle, layer-call checker, BF16 model loader and
deterministic GPQA S2 / LogiQA-BBH v1 extractors. Parsing does not read gold.

Gate C must first restore the original gold-free Main448 prepared pool from
`/jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/instruct-pool.json`
under its own authorized cloud access. Keep all 448 original source rows and
their existing shuffled options; then select the frozen 128 identities. Do not
rebuild from raw answer-bearing CSV, shuffle the subset, or use Diamond.
`load_selected_inputs` verifies original order and selected identity/index/task;
`prepare_row` checks the restored prompt/token IDs against the actual tokenizer.
LogiQA/BBH use the original Phase12 gold-free inference JSONL files.

Only after Gate C authorization, exact pool restoration, model/runtime closure
and its bounded preflight may `--execute` be used with explicit input/model/
fresh output paths, source revision, GPU family and rank/world-size. Gate B did
not run that mode. The current worker has fixed 8192-token budget and full-panel
pair sharding; a small preflight selection/launcher is a Gate C preparation item,
not permission to silently change generation budgets. C must verify real CUDA
gesvd/BF16, real cache behavior, context lengths, peak memory and safe packing.
The actual model remains `UNVERIFIED_OSS_COPY` until provenance is established.
