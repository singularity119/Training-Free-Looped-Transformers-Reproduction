import datetime
import json
from pathlib import Path
import urllib.request

root = Path(__file__).resolve().parent
receipt = json.loads((root/"receipt.json").read_text())
req = urllib.request.Request(receipt["trainingJobInfoUrl"], data=b"")
with urllib.request.urlopen(req, timeout=20) as response:
    job = json.load(response)["data"]
if any(job[k] != receipt[k] for k in ("modelTrainingJobId","modelTaskName")):
    raise RuntimeError("Job identity mismatch")
status = job["jobStatus"].upper()
mapping = {s: kind for kind, names in (
    ("waiting","NEW PENDING QUEUEING QUEUING WAITING"),("running","RUNNING"),
    ("success","SUCCESS SUCCEEDED COMPLETED FINISHED"),("failed","FAILED FAIL STOPPED CANCELED CANCELLED"))
    for s in names.split()}
snapshot = {k:job.get(k) for k in ("modelTrainingJobId","modelTaskName","jobStatus","fissionJobId",
    "trainingStartTime","trainingEndTime")}
snapshot["observed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
tmp = root/"monitor.tmp"
tmp.write_text(json.dumps(snapshot, indent=2))
tmp.replace(root/"monitor.json")
print(json.dumps(dict(tasks=[dict(id="job-"+str(job["modelTrainingJobId"]),state=mapping.get(status,"unknown"),
    evidence_revision="scheduler_"+status)],validation="pending")))
