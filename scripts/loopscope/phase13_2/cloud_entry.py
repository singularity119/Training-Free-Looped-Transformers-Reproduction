#!/usr/bin/env python3
"""Packaged as entry.py at bundle root; platform submission remains external."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--attempt-dir", required=True)
    parser.add_argument("--deadline-unix", required=True)
    parser.add_argument("--kernel-policy", choices=["native", "fused"], default="native")
    parser.add_argument("--allocated-gpus", type=int, choices=[1, 4, 8], default=1)
    args = parser.parse_args()
    ranks = {name: int(os.environ[name]) for name in
             ("RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK") if name in os.environ}
    if any(rank > 0 for rank in ranks.values()):
        print("Gate B single-worker preflight: nonzero platform rank exits without model work", ranks)
        return 0
    root = Path(__file__).resolve().parent
    command = [sys.executable, str(root / "scripts/loopscope/phase13_2/run_bounded.py"),
        "--checkpoint", args.checkpoint, "--attempt-dir", args.attempt_dir,
        "--deadline-unix", args.deadline_unix,
        "--representatives", str(root / "inputs/representatives.jsonl")]
    command.extend(["--kernel-policy", args.kernel_policy])
    env = dict(os.environ, P132_ALLOCATED_GPUS=str(args.allocated_gpus))
    if args.allocated_gpus in (4, 8):
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and not visible.strip():
            raise RuntimeError("empty platform CUDA_VISIBLE_DEVICES")
        env["P132_PLATFORM_CUDA_VISIBLE_DEVICES"] = visible if visible is not None else "unset"
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0].strip() if visible is not None else "0"
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
