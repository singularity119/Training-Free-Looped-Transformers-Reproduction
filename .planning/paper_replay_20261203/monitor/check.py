"""Query the accepted job and keep a small progress record for the replay."""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen
from datetime import datetime, timezone


HERE = Path(__file__).resolve().parent
binding = HERE / "active-attempt.json"
attempt = HERE.parent / (json.loads(binding.read_bytes())["attempt"] if binding.exists() else ".")
entry = Path(json.loads((attempt / "submission.json").read_bytes())["entry_file"])
OSS = "oss://sampool-bucket/deltalake/other_sample/" + str(entry.parent.relative_to("/jindofs_temp")) + "/output/"


def main():
    receipt = json.loads((attempt / "receipt.json").read_bytes())
    job = receipt["modelTrainingJobId"]
    with urlopen(receipt["trainingJobInfoUrl"], timeout=18) as response:
        info = json.load(response)["data"]
    if info["modelTrainingJobId"] != job or info["modelTaskName"] != receipt["modelTaskName"]:
        raise ValueError("wrong platform job")
    status = info["jobStatus"]
    states = {"NEW": "waiting", "PENDING": "waiting", "WAITING": "waiting",
              "RUNNING": "running", "COMPLETED": "success", "SUCCESS": "success",
              "FAILED": "failed", "STOPPED": "failed", "KILLED": "failed", "CANCELLED": "failed"}
    snapshot = {k: info.get(k) for k in ("modelTrainingJobId", "modelTaskName", "jobStatus",
                                          "trainingStartTime", "trainingEndTime", "fissionJobId")}
    snapshot["read_utc"] = datetime.now(timezone.utc).isoformat()
    listing = subprocess.run(["/Users/singularity/.local/bin/ossutil", "-e", "oss-cn-zhangjiakou.aliyuncs.com",
                              "ls", OSS], timeout=60, text=True, capture_output=True, check=True)
    paths = [line.split()[-1].removeprefix(OSS) for line in listing.stdout.splitlines()
             if OSS in line and not line.endswith("/")]
    environments = [p for p in paths if p.startswith("replay/attempts/") and p.endswith("/runtime.json")]
    if environments:
        local = (HERE if attempt == HERE.parent else attempt) / "runtime.json"
        if not local.is_file():
            tmp = HERE / "runtime.download"
            subprocess.run(["/Users/singularity/.local/bin/ossutil", "-e", "oss-cn-zhangjiakou.aliyuncs.com",
                            "cp", "-f", OSS + environments[-1], str(tmp)], check=True,
                           stdout=subprocess.DEVNULL, timeout=30)
            actual = json.loads(tmp.read_bytes())
            if "A100" not in actual["gpu"] or actual["visible_gpu_count"] != 1:
                raise ValueError("physical allocation mismatch")
            tmp.replace(local)
        actual = json.loads(local.read_bytes())
        snapshot["physical_runtime"] = {k: actual[k] for k in
            ("gpu", "visible_gpu_count", "torch", "transformers", "attention", "kernel_policy", "dtype")}
    snapshot.update(objects=len(paths), container_started=any(p.endswith("container.json") for p in paths),
                    writer_probe_passed=any(p.startswith("replay/attempts/") and p.endswith("/writer_probe.json")
                                            for p in paths),
                    path_records=sum(p.startswith("replay/records/") and "__" in p and p.endswith(".json")
                                     for p in paths),
                    verified_questions=sum(p.endswith("/verified.json") for p in paths),
                    pilot_evidence=[p for p in paths if "pilot" in p or "canary" in p][:8])
    tmp = HERE / "latest.tmp"
    tmp.write_text(json.dumps(snapshot, indent=2))
    tmp.replace(HERE / "latest.json")
    state = states.get(status, "unknown")
    tasks = [dict(id=f"lingjing-{job}", state=state)]
    validation = "pending"
    for phase, marker in (("canary", "replay/canary.json"), ("full", "replay/complete.json")):
        if marker not in paths:
            continue
        done = HERE.parent / "readback" / (phase + ".json")
        if not done.is_file():
            with (HERE / (phase + "-analysis.log")).open("a") as log:
                result = subprocess.run([sys.executable, str(HERE.parent / "finalize.py"), "--phase", phase,
                    "--python", "/Users/singularity/.agents/skill-runtime/venv/bin/python"],
                    stdout=log, stderr=subprocess.STDOUT, timeout=3000)
            if result.returncode:
                tasks.append(dict(id=f"lingjing-{job}-{phase}-readback", state="failed"))
                break
        if phase == "full" and done.is_file():
            validation = "validated"
    if state == "success" and validation == "pending":
        terminal = HERE / "first_success_epoch"
        if not terminal.exists():
            terminal.write_text(str(time.time()))
        if time.time() - float(terminal.read_text()) > 1800:
            validation = "invalid"
    print(json.dumps(dict(tasks=tasks, validation=validation)))


if __name__ == "__main__":
    main()
