# Gate D single script observer

Executor: 01a1b6d8-48ac-7261-b455-1f4170cbb7b4, local.
Planning: 01a1a694-bf18-72c1-b457-800c1c80cf38.
Monitor: skill script-task-monitor watch.py, one process and lock, hourly full-job checks.
Jobs: current exact receipts in active.json; updated as each independent task is accepted.
Healthy checks are silent. Failure or all-job completion queues one deduplicated event to this exact executor via codex queue --resume. CLI acceptance is not agent acknowledgement; executor writes the requested ack file after examining evidence.
On wake, independently inspect metadata and safe failure logs. Preserve failed attempts; only authorized missing/invalid fresh retries, no regeneration of U or truncated records. After all 1344 records and extractions are sealed, run independent script scoring with authorized gold mapping. Agent reads aggregate results only. Disable observer after all final evidence is delivered; do not establish another overlapping observer.
No monitor authority to submit, cancel, alter science, read gold, or contact other threads. If queue/resume fails, preserve notification_attention.json and report routing limitation. The local process requires this Mac to remain online.
