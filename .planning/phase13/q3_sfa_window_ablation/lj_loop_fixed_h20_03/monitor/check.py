"""Poll the exact active job. Inspect its per-attempt result only after failure."""
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
ENDPOINT = "oss-cn-zhangjiakou.aliyuncs.com"
STATES = {
    "NEW": "waiting", "PENDING": "waiting", "WAITING": "waiting", "QUEUEING": "waiting",
    "SCHEDULING": "waiting", "RUNNING": "running", "COMPLETED": "success",
    "SUCCESS": "success", "SUCCEEDED": "success", "FINISHED": "success",
    "FAILED": "failed", "STOPPED": "failed", "KILLED": "failed",
    "CANCELED": "failed", "CANCELLED": "failed",
}


def failure_kind(directory):
    config = json.loads((directory / "package/config.json").read_bytes())
    path = Path(config["output"]).relative_to("/jindofs_temp")
    prefix = f"oss://sampool-bucket/deltalake/other_sample/{path}/attempts/"
    def oss(*args):
        return subprocess.check_output(["/Users/singularity/.local/bin/ossutil", *args,
            "-e", ENDPOINT], stderr=subprocess.DEVNULL, timeout=10, text=True)
    attempts = [line.strip() for line in oss("ls", "-d", prefix).splitlines()
                if line.startswith(prefix + "node-") and line.endswith("/")]
    for attempt in attempts:
        try:
            result, _ = json.JSONDecoder().raw_decode(oss("cat", attempt + "full-result.json").lstrip())
        except (ValueError, subprocess.SubprocessError):
            continue
        if result.get("status") == "oom":
            return "confirmed_gpu_oom"
    return "inspect_first_worker_error"


active = json.loads((ROOT / "active.json").read_bytes())
receipt_path = (ROOT / active["receipt"]).resolve()
row = {"id": str(active["expected_task"]), "state": "query_error"}
try:
    r = json.loads(receipt_path.read_bytes())
    req = urllib.request.Request(r["trainingJobInfoUrl"], data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=12) as stream:
        reply = json.load(stream)
    job = reply["data"]
    if (reply["success"] and job["modelTrainingJobId"] == r["modelTrainingJobId"] == active["expected_job"]
            and r["globalParams"]["modelTrainingTaskId"] == active["expected_task"]):
        status = job["jobStatus"].upper()
        row["state"] = STATES.get(status, "unknown")
        if status == "FAILED":
            try:
                row["evidence_revision"] = failure_kind(receipt_path.parent)
            except (OSError, ValueError, subprocess.SubprocessError):
                row["evidence_revision"] = "inspect_first_worker_error"
        elif row["state"] == "failed":
            row["evidence_revision"] = status.lower()
except (KeyError, ValueError, OSError):
    pass
print(json.dumps({"tasks": [row], "validation": "pending"}))
