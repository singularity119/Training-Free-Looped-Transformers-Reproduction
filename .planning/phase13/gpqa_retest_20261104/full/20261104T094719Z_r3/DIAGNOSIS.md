# Gate F formal4: reuse successful local-source startup

formal3 task5025974/job4451458 FAILED. Worker18 raised EOFError: marshal data too short while importing phase12_worker from shared Jindo bytecode; other nonempty failures are SIGTERM cleanup. Worker25 reached checkpoint loading0/3. Full output inventory contains no raw/records, so all8064 pairs remain missing. No OOM or cu121 incompatibility evidence. Failed artifacts retained locally at formal3/failure_readback. User subsequently requested cleanup of failed task directories; terminal old OSS roots will be removed after new submission, retaining local receipts/diagnosis.

Old successful repair8_r3 uses node-local source and PYTHONDONTWRITEBYTECODE=1. Restore these in bootstrap: copy source once to fresh node-local tempfile, exclude pre-existing caches, record actual paths, and inherit disabled bytecode writes in coordinator/workers. Keep regular-file OSS deployment, isolated cu121, model, inputs, prompt, two waves,18groups,8A100×6batch1 workers unchanged. No protected core changes, no gold, no model download, no standalone preflight.

Targeted regression exercises actual bootstrap with48 child imports and a bad cache fixture; verifies local source, exact source content, inherited no-bytecode mode, and absence of output pyc. Related16tests:14pass/2tensor skips under system Python. Initial test mock intercepted platform.platform subprocess and was narrowed to nvidia-smi; final test passed. git diff --check passed; protected-core diff empty. Local import regression is not GPU acceptance.

formal3 monitor PID21361 stopped with identity/lock verification, event acknowledged. Resume same monitor directory at600seconds on new receipt; no second monitor.
