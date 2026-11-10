#!/usr/bin/env python3
"""One authorized CPU submission; capture receipt and stop only local waiter."""
import argparse
import datetime
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle
    config = json.loads((root / "submission.json").read_text())
    data_config = json.loads((root / "package/config.json").read_text())
    if (config["gpu_type"] != data_config.get("cpu_sku", "CPU-8")
            or config["gpu_type"] not in ("CPU-8", "CPU-32") or config["train_node_num"] != 1):
        raise ValueError("EXACT_CPU_REQUEST_REQUIRED")
    command = ["/Users/singularity/.local/bin/quakecmd", "train"]
    for key, value in config.items():
        command.extend(["--" + key, str(value)])
    with (root / "submission_started.json").open("x") as stream:
        json.dump({"command": command, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}, stream, ensure_ascii=False, indent=2)
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    selector = selectors.DefaultSelector()
    selector.register(child.stdout, selectors.EVENT_READ)
    deadline, buffer, receipt = time.monotonic() + 180, "", None
    decoder = json.JSONDecoder()
    errors = []
    while time.monotonic() < deadline and receipt is None:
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
                    value = decoder.raw_decode(buffer[index:])[0]
                except ValueError:
                    continue
                if not isinstance(value, dict):
                    continue
                if value.get("success") is False:
                    failure = {k: value[k] for k in ("success", "errorCode", "errorMsg", "message") if k in value}
                    if failure not in errors:
                        errors.append(failure)
                data = value.get("data", value)
                if isinstance(data, dict) and data.get("modelTrainingJobId") and data.get("trainingJobInfoUrl"):
                    if data.get("modelTaskName") != config["job_name"]:
                        raise ValueError("RECEIPT_IDENTITY_MISMATCH")
                    keys = ("requirementId", "modelTrainingJobId", "modelTaskName", "jobName", "jobStatus",
                            "trainingStartTime", "trainingEndTime", "fissionJobId", "jobViewUrl", "trainingJobInfoUrl", "globalParams")
                    receipt = {key: data.get(key) for key in keys}
                    with (root / "receipt.json").open("x") as stream:
                        json.dump(receipt, stream, ensure_ascii=False, indent=2)
                    print(json.dumps(receipt, ensure_ascii=False), flush=True)
                    break
        if child.poll() is not None and not selector.get_map():
            break
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    with (root / "client_exit.json").open("x") as stream:
        json.dump({"exit_code": child.returncode, "receipt_observed": receipt is not None,
                   "local_waiter_stopped": True, "cloud_cancel_called": False}, stream, indent=2)
    if receipt is None:
        with (root / "submission_error.json").open("x") as stream:
            json.dump({"receipt_observed": False, "errors": errors}, stream, ensure_ascii=False, indent=2)
        print(json.dumps({"submission_receipt": False, "errors": errors, "retry_permitted_without_lookup": False}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
