#!/usr/bin/env python3
"""One Gate B observer for Nebula GPU and Lingjing CPU; never submits jobs."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request

NEBULA = "/Users/singularity/.nvm/versions/node/v22.23.2/bin/nebula-cli"
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
EXECUTOR = "01a1a7c4-080e-7c33-be71-085adfff602d"
PLANNING = "01a1a694-bf18-72c1-b457-800c1c80cf38"


def write(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(path)


def query(job):
    receipt = json.loads((Path(job["bundle"]) / "receipt.json").read_text())
    if job["platform"] == "NEBULA":
        r = subprocess.run([NEBULA, "task", "get", receipt["task_id"], "--nebula_project", receipt["project"],
                            "--output", "json"], capture_output=True, text=True, timeout=40)
        if r.returncode:
            raise RuntimeError("NEBULA_QUERY_FAILED")
        raw = json.loads(r.stdout)
        task, app = raw["task"], raw.get("application") or {}
        if task["task_id"] != receipt["task_id"]:
            raise RuntimeError("TASK_IDENTITY_MISMATCH")
        status = str(app.get("status") or task["status"]).upper()
        return {"id": receipt["task_id"], "platform": job["platform"], "status": status,
                "task_status": task["status"], "queue": app.get("queue"),
                "created": task.get("gmt_create"), "modified": task.get("gmt_modified"),
                "requested_gpu": receipt["total_gpu"], "bundle": job["bundle"]}
    request = urllib.request.Request(receipt["trainingJobInfoUrl"], data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = json.load(response)
    data = reply["data"]
    if not reply["success"] or data["modelTrainingJobId"] != receipt["modelTrainingJobId"]:
        raise RuntimeError("TASK_IDENTITY_MISMATCH")
    return {"id": str(data["modelTrainingJobId"]), "platform": job["platform"],
            "status": data["jobStatus"].upper(), "start": data.get("trainingStartTime"),
            "end": data.get("trainingEndTime"), "requested_cpu": job["requested_cpu"],
            "bundle": job["bundle"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--executor", default=EXECUTOR)
    parser.add_argument("--gate", default="B", choices=["B", "C"])
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "watch.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    state_path = root / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"outbox": {}, "errors": {}}
    state.update(pid=os.getpid(), active=True, observation_paused=False, executor=args.executor, planning=PLANNING, gate=args.gate)
    for event, item in state["outbox"].items():
        if (root / ("ack-" + event)).exists():
            item["status"] = "agent_acknowledged"
    try:
        while not stop.is_set():
            config = json.loads((root / "active.json").read_text())
            if not config["jobs"]:
                state["stop_reason"] = "no_jobs"
                break
            rows, events = [], []
            for job in config["jobs"]:
                key = job["bundle"]
                try:
                    row = query(job)
                    state["errors"][key] = 0
                    if job.get("capacity_trials_uri") and row["status"] == "RUNNING":
                        event = "NEBULA_" + row["id"] + "_FIRST_CAPACITY_DATA"
                        if event not in state["outbox"]:
                            result = subprocess.run(["/Users/singularity/.local/bin/ossutil", "cat",
                                job["capacity_trials_uri"], "--endpoint", "oss-cn-zhangjiakou.aliyuncs.com",
                                "--retry-times", "0"], capture_output=True, text=True, timeout=25)
                            if result.returncode == 0:
                                data = json.JSONDecoder().raw_decode(result.stdout.lstrip())[0]
                                first = {name: value for name, value in data.items()
                                         if name.startswith("capacity_") and value.get("status") == "SUCCESS"
                                         and not value.get("source")}
                                if first:
                                    write(root / (event + ".json"), first)
                                    events.append(event)
                    if row["status"] in {"FINISHED", "SUCCESS", "SUCCEEDED", "COMPLETED", "FAIL", "FAILED", "STOPPED", "KILLED", "CANCELED", "CANCELLED"}:
                        events.append(row["platform"] + "_" + row["id"] + "_" + row["status"])
                except Exception as exc:
                    state["errors"][key] = state["errors"].get(key, 0) + 1
                    row = {"bundle": key, "status": "QUERY_UNKNOWN", "error_type": type(exc).__name__}
                    if state["errors"][key] >= 3:
                        events.append(Path(key).name + "_QUERY_UNKNOWN")
                rows.append(row)
            state.update(last_query_unix=time.time(), jobs=rows)
            write(root / "latest.json", {"observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "jobs": rows})
            new = [event for event in events if event not in state["outbox"]]
            if new:
                # Pause observation BEFORE queueing; all evidence retained until executor ack.
                state["observation_paused"] = True
                state["active"] = False
                for event in new:
                    state["outbox"][event] = {"status": "delivery_unknown", "attempted_at": time.time()}
                    write(state_path, state)
                    message = ("AUTOMATION_TERMINAL_RESUME Gate " + args.gate + " Phase14; event=" + event + "; evidence=" + str(root)
                        + ". Observer paused. Read state/latest, verify exact task, create ack-" + event
                        + "; verify evidence and continue current Gate only. No automatic resubmit, no next Gate, no real text/gold. Planning=" + PLANNING)
                    if config.get("resume_instruction"):
                        message += " User-authorized continuation: " + config["resume_instruction"]
                    try:
                        result = subprocess.run([CODEX, "queue", "--thread", args.executor, "--message", message, "--resume"],
                                                capture_output=True, timeout=60)
                        status = "delivery_unknown" if result.returncode else "queued_resume_unconfirmed"
                        state["outbox"][event]["warning"] = b"warning" in (result.stdout + result.stderr).lower()
                    except Exception:
                        status = "delivery_unknown"
                    state["outbox"][event]["status"] = status
                    write(state_path, state)
                break
            write(state_path, state)
            if args.once:
                break
            stop.wait(config.get("interval_seconds", 600))
    finally:
        state["active"] = False
        write(state_path, state)
        lock.close()


if __name__ == "__main__":
    main()
