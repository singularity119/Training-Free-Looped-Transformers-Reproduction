#!/usr/bin/env python3
"""Read-only collection observer for Gate C; no cloud mutations or result reads."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import urllib.request

EXECUTOR = "01a1e59a-9e0f-76b0-84c4-5cdba42fac22"
PLANNING = "01a1e477-3590-7042-ae01-13cb36a554ea"
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
SUCCESS = {"FINISHED", "SUCCESS", "SUCCEEDED", "COMPLETED"}
FAILURE = {"FAIL", "FAILED", "STOPPED", "KILLED", "CANCELED", "CANCELLED"}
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
        self.root, self.checker, self.notifier, self.clock = Path(root), checker, notifier, clock
        path = self.root / "watch-state.json"
        self.state = json.loads(path.read_text()) if path.exists() else {}
        self.state.setdefault("outbox", {})
        self.state.setdefault("jobs", {})
        self.state.setdefault("manifest_errors", 0)
        self.state.setdefault("observation_paused", False)
        self.state.update(pid=os.getpid(), active=True, executor=EXECUTOR, planning=PLANNING)
        self.persist()

    def persist(self):
        save(self.root / "watch-state.json", self.state)

    def read_jobs(self):
        manifest = json.loads((self.root / "manifest.json").read_text())
        jobs, seen = [], set()
        for entry in manifest["jobs"]:
            root = Path(entry["root"])
            if not root.is_absolute() or entry["policy"] not in {"q359"}:
                raise ValueError("invalid_manifest_job")
            receipt = json.loads((root / "receipt.json").read_text())
            identity = str(receipt["modelTrainingJobId"])
            if not SAFE.fullmatch(identity) or identity in seen:
                raise ValueError("invalid_or_duplicate_job_id")
            seen.add(identity)
            started = json.loads((root / "submission_started.json").read_text())
            deadline = started.get("deadline_unix")
            if deadline is not None and (not math.isfinite(deadline) or deadline <= 0):
                raise ValueError("invalid_deadline")
            jobs.append(dict(id=identity, root=str(root), receipt=receipt,
                             policy=entry["policy"], attempt=entry["attempt"], deadline_unix=deadline))
        if not jobs:
            raise ValueError("empty_job_manifest")
        return jobs, manifest.get("submission_complete") is True

    def event(self, event_id, reason, now):
        self.state.update(observation_paused=True, event_id=event_id, stop_reason=reason,
                          result_validation="pending_executor_validation")
        box = self.state["outbox"]
        if event_id in box:
            self.persist()
            return
        box[event_id] = {"status": "delivery_unknown", "attempted_at": now}
        self.persist()
        message = (f"Qwen3.5-9B Gate C observer event {event_id}; evidence={self.root}/watch-state.json. "
                   f"Observation paused. 成功时请回读校验366题及双位置覆盖，再按用户授权将轨迹交给Gate D聊天01a1e648-4e86-7773-a110-e3606c09f92f绘图打分。 请核查，不因状态直接重提。收到后创建 {self.root}/ack-{event_id}。")
        try:
            outcome = self.notifier(message)
        except Exception:
            outcome = {"status": "delivery_unknown"}
        status = outcome.get("status") if isinstance(outcome, dict) else None
        box[event_id]["status"] = status if status in {
            "queued_unconfirmed", "delivery_unknown", "not_started"} else "delivery_unknown"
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
        try:
            jobs, submission_complete = self.read_jobs()
            self.state["manifest_errors"] = 0
        except Exception as error:
            self.state["manifest_errors"] += 1
            self.state["manifest_error_type"] = type(error).__name__
            self.persist()
            if self.state["manifest_errors"] >= 3:
                self.event("collection_MANIFEST_ERRORS", "MANIFEST_ERRORS", now)
            return True
        self.state["active_job_ids"] = [job["id"] for job in jobs]
        self.state["submission_complete"] = submission_complete
        reasons, all_success = [], True
        for job in jobs:
            identity = job["id"]
            state = self.state["jobs"].setdefault(identity, {"query_errors": 0})
            state.update({k: job[k] for k in ("id", "root", "policy", "attempt", "deadline_unix")})
            try:
                result = self.checker(job["receipt"])
                if result["id"] != identity or not SAFE.fullmatch(result["status"]):
                    raise ValueError("checker_identity_or_status_mismatch")
                status = result["status"]
                state.update(query_errors=0, last_successful_query_unix=now, last_query_unix=now,
                             platform_status=status, last_success={"at": now, "status": status})
                state.pop("last_error_type", None)
                if status in FAILURE:
                    reasons.append((identity + "_" + status, status))
                if status not in SUCCESS:
                    all_success = False
                    if job["deadline_unix"] is not None and self.clock() >= job["deadline_unix"]:
                        reasons.append((identity + "_DEADLINE", "DEADLINE"))
            except Exception as error:
                all_success = False
                state["query_errors"] += 1
                state.update(last_error_type=type(error).__name__, last_query_unix=now)
                if state["query_errors"] >= 3:
                    reasons.append((identity + "_QUERY_ERRORS", "QUERY_ERRORS"))
                elif job["deadline_unix"] is not None and self.clock() >= job["deadline_unix"]:
                    reasons.append((identity + "_DEADLINE", "DEADLINE"))
        self.persist()
        if reasons:
            self.event(*reasons[0], now)
        elif all_success and submission_complete:
            event_id = "collection_" + "_".join(sorted(job["id"] for job in jobs)) + "_ALL_SUCCESS"
            self.event(event_id, "ALL_SUCCESS", now)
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
            # Once paused, only local ACK is checked; there are no cloud reads.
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
