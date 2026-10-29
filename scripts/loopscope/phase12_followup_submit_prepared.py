#!/usr/bin/env python3
"""Preview a continuation; explicit --submit first requires the source job terminal."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

TERMINAL = {"COMPLETED", "SUCCESS", "SUCCEEDED", "FAILED", "STOPPED", "CANCELED", "CANCELLED", "TIMEOUT"}


def prior_states(job_ids):
    result = []
    for job in job_ids:
        url = "https://quakestudio.alibaba-inc.com/openapi/autoModel/getTrainingJobInfo?empId=557030&projectName=volcano&modelTrainingJobId=" + str(job)
        with urllib.request.urlopen(urllib.request.Request(url, data=b""), timeout=20) as response:
            value = json.load(response)
        if not value.get("success") or value["data"]["modelTrainingJobId"] != job:
            raise ValueError("prior job state could not be verified")
        state = value["data"]
        result.append({"job_id": job, "status": state["jobStatus"]})
    if not result or any(row["status"] not in TERMINAL for row in result):
        raise ValueError("source job is still active or unknown; nothing published or submitted")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--submit", action="store_true", help="requires a subsequent explicit user instruction")
    args = parser.parse_args()
    root = args.bundle
    config = json.loads((root / "experiment.json").read_text())
    submission = json.loads((root / "submission.json").read_text())
    profile = (submission["gpu_type"], submission["train_node_num"], submission.get("quota_project"), config["packing"])
    allowed = {("H20-8x", 8, "h20_agi_large_16", 2),
               ("A100-8x-640G", 16, "a100_agi_large_16", 3),
               ("A100", 6, None, 3)}
    if config["planned_records"] != 17035 or profile not in allowed:
        raise ValueError("prepared continuation configuration differs")
    if not args.submit:
        print(json.dumps({"status": "PREPARED_ONLY_NOT_SUBMITTED", "records": 17035,
            "physical_cards": submission["train_node_num"], "workers": submission["train_node_num"] * config["packing"], "prior_jobs_must_be_terminal": config["prior_job_ids"],
            "final_missing_selection": "computed from closed raw twice after stop; not frozen now",
            "speedup": "UNMEASURED"}))
        return
    if os.environ.get("QUAKE_TRAIN_ENV") == "pre":
        raise ValueError("unexpected pre-production client environment")
    states = prior_states(config["prior_job_ids"])
    with (root / "submission_started.json").open("x") as stream:
        json.dump({"explicit_submit_command": True, "prior_states": states}, stream)
    cli = str(Path.home() / ".local/bin/ossutil")
    flags = ["-e", "oss-cn-zhangjiakou.aliyuncs.com", "--retry-times", "0", "--connect-timeout", "5", "--read-timeout", "60"]
    readbacks = []
    for name in ("runtime.tar.gz", "start.py", "experiment.json", "task_description.txt"):
        destination = config["oss_root"] + name
        subprocess.run([cli, "cp", str(root / name), destination, *flags], check=True, timeout=90)
        check = subprocess.run([cli, "cat", destination, "--quiet", *flags], check=True, capture_output=True, timeout=90)
        if check.stdout != (root / name).read_bytes():
            raise ValueError("direct OSS readback differs: " + name)
        readbacks.append({"object": destination, "direct_readback_equal": True})
    (root / "oss_readback.json").write_text(json.dumps(readbacks, indent=2) + "\n")
    command = [str(Path.home() / ".local/bin/quakecmd"), "train"]
    for name, value in submission.items():
        command.extend(["--" + name, str(value)])
    (root / "submit_command.json").write_text(json.dumps(command, indent=2) + "\n")
    receipt = None
    with (root / "submit.log").open("x") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        began = time.monotonic()
        try:
            while time.monotonic() - began < 180:
                time.sleep(.5)
                for line in (root / "submit.log").read_text().splitlines():
                    if "result: {" not in line:
                        continue
                    try:
                        value = json.loads(line.split("result: ", 1)[1])
                    except json.JSONDecodeError:
                        continue
                    data = value.get("data")
                    if value.get("success") and isinstance(data, dict) and data.get("modelTrainingJobId") and data.get("modelTaskName") == submission["job_name"]:
                        receipt = data
                if receipt is not None or child.poll() is not None:
                    break
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=15)  # Stop local CLI polling only; never cancel the remote job.
    if receipt is None:
        (root / "submission_unknown.json").write_text(json.dumps({"do_not_resubmit": True}) + "\n")
        raise RuntimeError("submission response unknown or rejected; preserve log and verify before any retry")
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
