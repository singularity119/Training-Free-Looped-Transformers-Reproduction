# Gate D submitted evaluation

Executor `01a1b6d8-48ac-7261-b455-1f4170cbb7b4`, planning `01a1a694-bf18-72c1-b457-800c1c80cf38`.
Source branch `loopscope`, HEAD `014cb577e387fde976bf9b649d066f3577686c9b`; pre-existing dirty preserved. No Git commit/push/reset/stash. Each bundle provenance and actual source tree are retained.

| Group | Task | Job | Requested GPUs |
|---|---:|---:|---:|
| CE | 5042896 | 4465566 | 8 A100 |
| SP | 5042899 | 4465569 | 8 A100 |
| FROB | 5042900 | 4465570 | 8 A100 |

All use `a100_agi_large_32` and `A100-8x-640G`; 24 requested GPUs including queue. Three independent tasks and OSS roots `phase14/gpqa/d1_20261108/{ce,sp,frob}`. Latest submission confirmation: all NEW, no fission ID or runtime evidence yet. Read the monitor's latest.json for subsequent state, not this snapshot.

Each task uses actual Phase14LoopModel FULL load_checkpoint, window15–18/K2/Euler0.5, per-iteration KV, no training regularizer. Template is Phase14 contract section6 (handoff's section7 reference is a numbering typo). BF16/SDPA, single-user native chat, greedy batch1, max8192, EOS151645/151643; three groups each448. Strict last nonempty line parser frozen before run. Synthetic cache equivalence and max-input/full8192-KV shape preflight precede formal generation; packing selected from measured peak/context/headroom, capped4. This resource probe is not an accuracy sample.

Official image: `reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0`, previously successful Phase14 Gate A a5/job4452343 (live terminal confirmation obtained). Current internal image/resource page access failed due IAB tool timeout and inaccessible web page. No alternate browser or credential bypass used. Server accepted all three exact quota32 requests; allocation, actual pull and GPU model still require runtime evidence. Infer image Torch2.10/CUDA12.8 differs from training Torch2.6/CUDA12.8; Transformers fixed4.57.1, vendor Torch/CUDA protected and recorded. Do not claim numerical equivalence merely from CUDA version.

Validation: 4 protocol tests passed, staged pure-Python import passed, git diff --check passed, monitor template10 tests passed. 34 uploaded files including existing gold-free pool had direct byte-equal readback. Agent did not read questions, gold, generated text, or correctness. Checkpoint config-only read confirmed scope/window/K and CE/SP/FROB metadata.

Single script observer: PID35712 at initial launch, exact script/lock/state and first successful query verified; hourly, healthy silent, no resubmission. active.json holds all three receipts; checker has verified them once. Completion/exception wake target is this executor, not planning. Queue API help verified; real terminal notification/ack not yet tested. Local Mac uptime required. See monitor/continuation.md.

Remaining: runtime load/cache/memory preflight, all1344 valid records, extraction seal, independent script gold scoring, aggregate report, terminal delivery. Failed attempts must remain; retry only missing/invalid under unchanged science. U/truncated are retained. No Gate PASS declared.

Prepared scoring entry: `scripts/loopscope/phase14_gpqa_score.py --ce-root <ce/output> --sp-root <sp/output> --frob-root <frob/output> --gold /jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/sealed/gpqa_main-gold.jsonl --output <fresh-score-root>`. Not uploaded or executed yet. Script verifies prepared inputs against the gold-free original pool, all three raw memberships and extraction seals, then persists aggregate_barrier.json before first opening gold. Replays original option shuffle seed20261008; emits only aggregate summary to stdout. Scored per-item records remain cloud-side. Five protocol/scoring synthetic tests passed, including incomplete coverage preventing gold access. Actual gold was not read.
