#!/usr/bin/env python3
"""Submit one prepared Gate B task; secrets stay in child memory, logs redacted."""
import argparse
import configparser
import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    root = args.bundle.resolve()
    config = json.loads((root / "submission.json").read_text())
    cluster = json.loads((root / "package/cluster.json").read_text())
    total = int(config["worker_count"]) * cluster["worker"]["gpu"] / 100
    if not 1 <= total <= 16:
        raise ValueError("TASK_GPU_LIMIT")
    print(json.dumps({"job_name": config["job_name"], "total_gpu": total, "queue": config["queue"],
                      "project": config["nebula_project"], "submit": args.submit}), flush=True)
    if not args.submit:
        return
    from phase14_nebula_admission import check_admission
    admission = check_admission(root, total, config)
    (root / "resource_admission.json").write_text(json.dumps(admission, indent=2))
    with (root / "submission_started.json").open("x") as stream:
        json.dump({"time": datetime.datetime.now(datetime.timezone.utc).isoformat(), "job_name": config["job_name"], "total_gpu": total}, stream)
    secrets = configparser.RawConfigParser()
    secrets.read(Path.home() / ".ossutilconfig")
    access_id, access_key = secrets["default"]["accesskeyid"], secrets["default"]["accesskeysecret"]
    command = ["/Users/singularity/.nvm/versions/node/v22.23.2/bin/nebula-cli", "run", "mdl"]
    command += ["--" + key + "=" + str(value) for key, value in config.items()]
    for key, value in (("access_id", access_id), ("access_key", access_key),
                       ("oss_access_id", access_id), ("oss_access_key", access_key)):
        command.append("--" + key + "=" + value)
    process = subprocess.Popen(command, cwd=root / "package", stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    text = ""
    with (root / "submission.log").open("x") as log:
        for line in process.stdout:
            line = line.replace(access_id, "[redacted]").replace(access_key, "[redacted]")
            line = re.sub(r"https?://[^\s\"']*(?:Signature=|OSSAccessKeyId=)[^\s\"']*", "[signed-url-redacted]", line)
            text += line
            log.write(line)
            log.flush()
    code = process.wait()
    (root / "client_exit.json").write_text(json.dumps({"exit_code": code}))
    ids = re.findall(r"(?:task_id=|taskId[\"'\s:]+|Task ID[:\s]+)([0-9a-f]{32})", text)
    if ids:
        task = ids[-1]
        receipt = {"task_id": task, "job_name": config["job_name"], "project": config["nebula_project"],
                   "total_gpu": total, "logview": "https://nebula2.alibaba-inc.com/log/logview/xdl/view?task_id=" + task}
        (root / "receipt.json").write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt))
    else:
        print(json.dumps({"exit_code": code, "receipt_unparsed": True, "must_lookup_before_retry": True}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
