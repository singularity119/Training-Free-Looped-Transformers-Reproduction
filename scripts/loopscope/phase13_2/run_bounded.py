#!/usr/bin/env python3
"""Fresh preflight with a 29-minute cap; no scheduler/download/install/retry."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--representatives", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    args = parser.parse_args()
    args.attempt_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, PYTHONPATH=str(root / "src"), TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, str(Path(__file__).with_name("preflight.py")),
        "--checkpoint", str(args.checkpoint), "--representatives", str(args.representatives),
        "--output-dir", str(args.attempt_dir / "evidence")]
    started = time.monotonic()
    receipt = {"command": command, "hard_timeout_seconds": 1740,
               "requested_gpu_count": 1, "submission_performed": False}
    with (args.attempt_dir / "launch.json").open("x") as handle:
        json.dump(receipt, handle, indent=2)
    with (args.attempt_dir / "process.log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            result = process.wait(timeout=1740)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            result, timed_out = 124, True
    with (args.attempt_dir / "process_exit.json").open("x") as handle:
        json.dump({"exit_code": result, "timed_out": timed_out,
                   "elapsed_seconds": time.monotonic() - started}, handle, indent=2)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
