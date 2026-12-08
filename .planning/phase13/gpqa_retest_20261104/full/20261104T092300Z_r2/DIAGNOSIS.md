# Gate F formal3: JSONL record boundary repair

Prior formal2 task5025933/job4451417 FAILED17:18:19. One coordinator and isolated cu121 setup succeeded: Python3.10.10,torch2.3.1+cu121,transformers4.51.3.448 tokenizer projections and48worker log files exist.40logs explicitly end in identical JSONDecodeError;8were terminated by fail-fast coordinator. No per-worker runtime/model receipts or generated raw exist. Failure artifacts under formal2/failure_readback.

Concrete root cause: three U+2028 characters in valid JSON string values inside panel.jsonl. str.splitlines produces451pieces from448LF-delimited records and truncates a JSON string at piece12. Reading with file iteration produces448valid unique identities with unchanged text/token values. This is a parsing/serialization-path bug, not malformed source data, GPU OOM or cu121 incompatibility.

Minimal repair: worker uses UTF8 file-line iteration instead of str.splitlines. No changes to input/prompt/options/tokenizer, numerical config, worker count, model or environment. Regression tests include U+2028 in choice/prompt, preserving exact row contents; real cloud panel CLI inspect exits0 with56assignments for rank0 of48. Related15tests13pass/2tensor skips; git diff --check0. Existing platform-rank fix retained. No standalone GPU preflight.

New attemptformal3/root20261104T092300Z_r2 retains all prior failed artifacts; all8064pairs missing, no successful pair repeated. Same8A100×6independentbatch1,cu121,oldOSS UNVERIFIED_OSS_COPY,18groups two waves. Monitor16767stopped, ack-job-4451417_failed_runtime_failure created; same monitor directory will retarget upon verified receipt at600seconds. No gold or scoring.
