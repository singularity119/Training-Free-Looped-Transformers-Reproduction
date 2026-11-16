#!/usr/bin/env python3
"""Bound installation + preflight; this does not bound platform allocation."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def remaining_timeout(deadline_unix, now_unix):
    """Submission deadline includes queue/startup conservatively once we start.

    Five seconds are reserved for process-group termination. A delayed entry
    does no installation or model load after the deadline.
    """
    if not math.isfinite(deadline_unix):
        raise ValueError("finite submission-time deadline required")
    return max(0.0, min(1440.0, deadline_unix - now_unix - 5.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--representatives", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--deadline-unix", type=float, required=True,
                        help="absolute timestamp frozen before submission; not a scheduler timeout")
    parser.add_argument("--kernel-policy", choices=["native", "fused"], default="native")
    args = parser.parse_args()
    args.attempt_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, PYTHONPATH=str(root / "src"), TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, str(Path(__file__).with_name("bootstrap_env.py")),
        "--checkpoint", str(args.checkpoint), "--representatives", str(args.representatives),
        "--attempt-dir", str(args.attempt_dir)]
    command.extend(["--kernel-policy", args.kernel_policy])
    started = time.monotonic()
    timeout = remaining_timeout(args.deadline_unix, time.time())
    receipt = {"command": command, "entry_timeout_seconds": timeout,
               "submission_deadline_unix": args.deadline_unix,
               "termination_grace_seconds": 5, "install_included": True,
               "platform_allocation_bound": False,
               "requested_gpu_count": int(os.environ.get("P132_ALLOCATED_GPUS", "1")),
               "worker_gpu_count": 1, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "platform_cuda_visible_devices": os.environ.get("P132_PLATFORM_CUDA_VISIBLE_DEVICES"),
               "submission_performed": False}
    with (args.attempt_dir / "launch.json").open("x") as handle:
        json.dump(receipt, handle, indent=2)
    if timeout <= 0:
        with (args.attempt_dir / "process_exit.json").open("x") as handle:
            json.dump({"exit_code": 124, "timed_out": True,
                       "stage": "entry_deadline_already_expired", "child_started": False}, handle)
        return 124
    with (args.attempt_dir / "process.log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            result = process.wait(timeout=timeout)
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
