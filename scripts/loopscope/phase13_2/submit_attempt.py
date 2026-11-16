#!/usr/bin/env python3
"""Submit one authorized A100 small-pool request; never retries or cancels."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from zoneinfo import ZoneInfo


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--name-tag", choices=["pb", "pn", "pf"], default="pb")
    args = parser.parse_args()
    config = json.loads((args.root / "submission_base.json").read_text())
    small = (config["gpu_type"], config["train_node_num"]) == ("A100", 1) and "quota_project" not in config
    large = (config["gpu_type"], config["train_node_num"], config.get("quota_project")) in (("A100-4x", 4, "a100_agi_large_16"), ("A100-8x-640G", 8, "a100_agi_large_16"))
    if not (small or large):
        raise ValueError("outside authorized A100 single-small or four-large allocation")
    common = json.loads(config.get("common_config", "{}"))
    if any(key in common for key in ("quota_project", "quotaProject", "projectName")):
        raise ValueError("do not inject an equivalent quota field into common_config")
    if os.environ.get("QUAKE_TRAIN_ENV") == "pre":
        raise ValueError("preproduction environment forbidden")
    if len(config["entry_file"].encode()) > 98:
        raise ValueError("entry too long")
    if not args.submit:
        print(json.dumps({"mode": "preview", "config": config}, ensure_ascii=False))
        return 0
    started = time.time()
    deadline = started + 1500
    config["job_name"] = "expr_" + args.name_tag + "_q35_v1_t_" + datetime.fromtimestamp(started, ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d%H%M%S")
    config["training_start_params"] += " --deadline-unix " + str(deadline)
    if not 8 <= len(config["job_name"]) <= 32:
        raise ValueError("invalid job name length")
    command = ["/Users/singularity/.local/bin/quakecmd", "train"]
    for key, value in config.items():
        command.extend(["--" + key, str(value)])
    write(args.root / "submission_started.json", {"started_unix": started,
          "deadline_unix": deadline, "config": config, "command": command})
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True)
    selector = selectors.DefaultSelector()
    selector.register(child.stdout, selectors.EVENT_READ)
    stop, buffer, receipt, errors = time.monotonic() + 180, "", None, []
    decoder = json.JSONDecoder()
    try:
        while time.monotonic() < stop and receipt is None:
            for key, _ in selector.select(timeout=1):
                chunk = os.read(key.fileobj.fileno(), 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    break
                buffer += chunk.decode(errors="replace")
                for index, char in enumerate(buffer):
                    if char != "{":
                        continue
                    try:
                        obj = decoder.raw_decode(buffer[index:])[0]
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("success") is False:
                        message = str(obj.get("errorMsg") or obj.get("errorMessage") or obj.get("message") or obj.get("errorDesc") or "")
                        message = re.sub(r"https?://\S+", "[URL]", message)
                        message = re.sub(r"(?i)(token|secret|password|signature)\s*[=:]\s*\S+", r"\1=[redacted]", message)
                        error = {"errorCode": obj.get("errorCode"), "message": message[:600]}
                        if error not in errors:
                            errors.append(error)
                    data = obj.get("data", obj)
                    if isinstance(data, dict) and data.get("modelTrainingJobId") and data.get("trainingJobInfoUrl"):
                        if data.get("modelTaskName") != config["job_name"]:
                            raise ValueError("receipt task identity mismatch")
                        names = ("requirementId", "modelTrainingJobId", "modelTaskName", "jobName", "jobStatus",
                                 "trainingStartTime", "trainingEndTime", "fissionJobId", "jobViewUrl", "trainingJobInfoUrl")
                        receipt = {name: data.get(name) for name in names}
                        write(args.root / "receipt.json", receipt)
                        break
            if child.poll() is not None and not selector.get_map():
                break
    finally:
        selector.close()
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        write(args.root / "client_exit.json", {"exit_code": child.returncode,
              "receipt_observed": receipt is not None, "cloud_cancel_called": False})
    if receipt:
        print(json.dumps({"receipt_observed": True, "job_name": config["job_name"],
            "job_id": receipt["modelTrainingJobId"], "job_url": receipt["jobViewUrl"],
            "status": receipt["jobStatus"], "deadline_unix": deadline}, ensure_ascii=False))
        return 0
    write(args.root / "submission_error.json", {"errors": errors, "receipt_observed": False,
           "unknown_requires_lookup": not bool(errors)})
    print(json.dumps({"receipt_observed": False, "job_name": config["job_name"], "errors": errors}, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
