# Download observability repair

Old job 4452040 was manually stopped by the user; API confirmed STOPPED at 2026-11-05 00:31:02. No claim is made that the old process was proven stalled: prior telemetry cannot distinguish network activity from FUSE blocking.

Fresh task 5026812 / job 4452282, CPU32 / 128GiB / 24 workers / zero GPU. Scientific data revision, tokenizer, filter/split and output contract unchanged.

Network transfer now uses curl to node-local scratch, then publishes to Jindo separately. Safe progress every 30 seconds records bytes, average throughput, phase and heartbeat time. Parent enforces 120 seconds without byte growth and 1800 seconds per endpoint; curl also enforces connect timeout 30 seconds and low speed below 64KiB/s for 120 seconds. Publication runs in a separate process with 300-second deadline. Failure exits the job; no automatic resubmission. Existing six-hour outer bound remains. No dataset transit through Mac.

Synthetic localhost tests: a 4096-byte transfer published exactly; a stalled response was killed under the shortened test deadline without a success artifact. Compile and diff checks passed. Runtime cloud transfer remains unverified until new task starts.

Existing single observer now targets this task. It records progress and alerts on stale download/publication heartbeat as unknown, not a platform failure. 600-second startup checks transition to 3600 only after actual processing evidence.
