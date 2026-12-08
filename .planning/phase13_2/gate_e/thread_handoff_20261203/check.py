"""Read the scheduler state of each Lingjing receipt in the Gate E handoff."""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PLANNING = ROOT.parents[2]
STATES = {
    "NEW": "waiting", "WAITING": "waiting", "PENDING": "waiting",
    "QUEUEING": "waiting", "SCHEDULING": "waiting", "RUNNING": "running",
    "COMPLETED": "success", "SUCCEEDED": "success", "FINISHED": "success",
    "SUCCESS": "success", "FAILED": "failed", "STOPPED": "failed",
    "KILLED": "failed", "CANCELED": "failed", "CANCELLED": "failed",
}


def check(entry):
    task_id, directory = entry
    try:
        receipt = json.loads((PLANNING / directory / "receipt.json").read_bytes())
        request = urllib.request.Request(receipt["trainingJobInfoUrl"], data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=12) as response:
            reply = json.load(response)
        data = reply["data"]
        if (str(receipt["globalParams"]["modelTrainingTaskId"]) != task_id
                or not reply["success"] or data["modelTrainingJobId"] != receipt["modelTrainingJobId"]):
            raise ValueError("receipt mismatch")
        state = STATES.get(data["jobStatus"].upper(), "unknown")
    except (OSError, ValueError, TypeError, KeyError):
        state = "query_error"
    return {"id": task_id, "state": state}


if __name__ == "__main__":
    config = json.loads((ROOT / "monitor-config.json").read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, config["receipts"].items()))
    print(json.dumps({"tasks": rows, "validation": "pending"}))
