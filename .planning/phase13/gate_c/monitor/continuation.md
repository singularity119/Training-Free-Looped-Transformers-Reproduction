# Gate C continuation route

Executor: 01a19b92-06a7-77c0-8653-d58f961f6915
Planning recipient: 01a19b71-a6dc-7bb1-aaba-c3e385861a4c
Authority: Phase13 control and gate_c_handoff; no gold or Gate D access.
Target: exact receipt and attempt roots in active.json, reloaded by each bounded checker call.
Cadence: preflight smoke600 seconds, formal full3600 seconds. Normal queries silent.

On terminal detection, watch.py freezes its terminal snapshot and stops querying that attempt, persists outbox intent, then invokes codex queue --thread exact executor --resume. It retains queue-success/unconfirmed state; exit0 alone is not executor acknowledgment. Until ack it remains only a delivery-state observer. Executor must read latest.json and outbox, create ack-<eventID>, verify PID/command, stop observer before repair or retarget, and record lifecycle evidence. Never automatically resubmit.

Preflight success: independently read attempt_complete, input_inventory, worker env and six raw records; verify same runtime/commit, <1800s end-to-end, input token projection, six-arm prefill/decode/cache/SVD diagnostics. Then select input upper tail B/B-MN formal canary from inventory, preserve8192, measure peak and throughput before wider packing/full3840. Success pairs are retained only from formal attempts. Failure: characterize startup/launcher/model/data/runtime error and repair within existing frozen contract on fresh paths. User STOPPED requires intention check, not mechanical revival.

If queue delivery/resume unavailable or unconfirmed, preserve notification_attention.json and relay AUTOMATION_RELAY_REQUIRED with paths and exact executor to planning. Planning should route a new turn to this same executor. Script never owns retries, cancellations, science, next Gate, or other monitors.

Local process depends on host remaining online; sleep pauses polling. No daemon persistence across host restart is claimed. Actual queue/ack end-to-end validation awaits a real terminal event.
