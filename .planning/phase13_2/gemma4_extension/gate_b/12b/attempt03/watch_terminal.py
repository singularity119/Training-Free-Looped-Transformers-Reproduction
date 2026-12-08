#!/usr/bin/env python3
"""Read-only Gate B observer; cloud actions belong to the bound executor."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import urllib.request

EXECUTOR = "01a1e4b7-f632-7b43-b2cc-28c747a3884f"
PLANNING = "01a1e477-3590-7042-ae01-13cb36a554ea"
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
TERMINAL = {"FINISHED", "SUCCESS", "SUCCEEDED", "COMPLETED", "FAIL", "FAILED",
            "STOPPED", "KILLED", "CANCELED", "CANCELLED"}
SAFE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def save(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def lock_root(root):
    lock = (root / "watch.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def query(receipt):
    request = urllib.request.Request(receipt["trainingJobInfoUrl"], data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        reply = json.load(response)
    data = reply["data"]
    identity = str(data["modelTrainingJobId"])
    if reply.get("success") is not True or identity != str(receipt["modelTrainingJobId"]):
        raise ValueError("task_identity_mismatch")
    status = str(data["jobStatus"]).upper()
    if not SAFE.fullmatch(status):
        raise ValueError("invalid_status")
    return {"id": identity, "status": status}


def notify(message):
    try:
        result = subprocess.run([CODEX, "queue", "--thread", EXECUTOR,
                                 "--message", message, "--resume"],
                                capture_output=True, timeout=30)
        return {"status": "queued_unconfirmed" if result.returncode == 0 else "delivery_unknown",
                "warning": b"warning" in (result.stdout + result.stderr).lower(),
                "exit_code": result.returncode}
    except (FileNotFoundError, PermissionError):
        return {"status": "not_started"}
    except Exception:
        return {"status": "delivery_unknown"}


class Watch:
    def __init__(self, root, checker=query, notifier=notify, clock=time.time):
        self.root, self.checker, self.notifier, self.clock = root, checker, notifier, clock
        self.receipt = json.loads((root / "receipt.json").read_text())
        self.identity = str(self.receipt["modelTrainingJobId"])
        if not SAFE.fullmatch(self.identity):
            raise ValueError("invalid_job_id")
        started = json.loads((root / "submission_started.json").read_text())
        self.deadline = float(started["deadline_unix"])
        if self.deadline != float(started["started_unix"]) + 1500:
            raise ValueError("deadline_must_equal_submission_plus_1500_seconds")
        path = root / "watch-state.json"
        self.state = json.loads(path.read_text()) if path.exists() else {}
        if self.state.get("job_id", self.identity) != self.identity:
            raise ValueError("existing_observer_job_mismatch")
        self.state.setdefault("outbox", {})
        self.state.setdefault("query_errors", 0)
        self.state.setdefault("observation_paused", False)
        self.state.update(pid=os.getpid(), active=True, job_id=self.identity,
                          executor=EXECUTOR, planning=PLANNING, deadline_unix=self.deadline)
        self.persist()

    def persist(self):
        save(self.root / "watch-state.json", self.state)

    def event(self, reason, now):
        event_id = self.identity + "_" + reason
        self.state.update(observation_paused=True, event_id=event_id, stop_reason=reason)
        box = self.state["outbox"]
        if event_id in box:
            self.persist()
            return
        # Persist intent and stop cloud observation BEFORE attempting notification.
        box[event_id] = {"status": "delivery_unknown", "attempted_at": now}
        self.persist()
        message = (f"Gate B Phase13-2 observer event {event_id}; evidence={self.root}/watch-state.json. "
                   f"Observation paused. 请核查，不因状态直接重提。收到后创建 {self.root}/ack-{event_id}。")
        try:
            outcome = self.notifier(message)
        except Exception:
            outcome = {"status": "delivery_unknown"}
        allowed = {"queued_unconfirmed", "delivery_unknown", "not_started"}
        status = outcome.get("status") if isinstance(outcome, dict) else None
        box[event_id]["status"] = status if status in allowed else "delivery_unknown"
        box[event_id]["warning"] = bool(outcome.get("warning", False)) if isinstance(outcome, dict) else False
        if isinstance(outcome, dict) and isinstance(outcome.get("exit_code"), int):
            box[event_id]["exit_code"] = outcome["exit_code"]
        self.persist()
        save(self.root / "notification_attention.json", {
            "event_id": event_id, "status": box[event_id]["status"],
            "action": "verify_executor_receipt_and_ack; do_not_enqueue_again_without_reconciliation"})

    def tick(self):
        now = self.clock()
        self.state["last_tick_unix"] = now
        for event_id, item in self.state["outbox"].items():
            if (self.root / ("ack-" + event_id)).exists():
                item["status"] = "agent_acknowledged"
        if self.state["observation_paused"]:
            acknowledged = bool(self.state["outbox"]) and all(
                item["status"] == "agent_acknowledged" for item in self.state["outbox"].values())
            if acknowledged:
                self.state.update(active=False, stop_reason="agent_acknowledged")
            self.persist()
            return not acknowledged
        reason = None
        try:
            row = self.checker(self.receipt)
            if row["id"] != self.identity or not SAFE.fullmatch(row["status"]):
                raise ValueError("checker_identity_or_status_mismatch")
            self.state.update(query_errors=0, last_successful_query_unix=now,
                              platform_status=row["status"], last_query_unix=now)
            self.state.pop("last_error_type", None)
            if row["status"] in TERMINAL:
                reason = row["status"]
                self.state["result_validation"] = "pending_executor_validation"
        except Exception as error:
            self.state["query_errors"] += 1
            self.state.update(last_error_type=type(error).__name__, last_query_unix=now)
            if self.state["query_errors"] >= 3:
                reason = "QUERY_ERRORS"
        if reason is None and self.clock() >= self.deadline:
            # Cloud entry enforces the deadline; observe until platform finalization.
            self.state.setdefault("deadline_observed_unix", self.clock())
        self.persist()
        if reason:
            self.event(reason, now)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    lock = lock_root(root)
    if lock is None:
        return
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    watch = None
    try:
        watch = Watch(root)
        while not stop.is_set():
            if not watch.tick() or args.once:
                break
            # Paused observers only look for a local ACK; no further API queries.
            stop.wait(30)
    except Exception as error:
        save(root / "watch-fatal.json", {"error_type": type(error).__name__, "at": time.time()})
        raise SystemExit(1)
    finally:
        if watch is not None:
            watch.state["active"] = False
            watch.state["process_exit_unix"] = time.time()
            watch.persist()
        lock.close()


if __name__ == "__main__":
    main()
