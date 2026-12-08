import json
from pathlib import Path
import urllib.request

receipt = json.loads((Path(__file__).resolve().parents[1] / "receipt.json").read_bytes())
row = {"id": str(receipt["globalParams"]["modelTrainingTaskId"]), "state": "query_error"}
states = {"NEW": "waiting", "WAITING": "waiting", "PENDING": "waiting", "SCHEDULING": "waiting",
          "QUEUEING": "waiting", "RUNNING": "running", "COMPLETED": "success",
          "FAILED": "failed", "STOPPED": "failed", "KILLED": "failed", "CANCELED": "failed"}
try:
    request = urllib.request.Request(receipt["trainingJobInfoUrl"], data=b"")
    with urllib.request.urlopen(request, timeout=15) as response:
        reply = json.load(response)
    job = reply["data"]
    if reply["success"] and job["modelTrainingJobId"] == receipt["modelTrainingJobId"] and job["modelTaskName"] == receipt["modelTaskName"]:
        row["state"] = states.get(job["jobStatus"].upper(), "unknown")
except (KeyError, OSError, ValueError):
    pass
print(json.dumps({"tasks": [row], "validation": "pending"}))
