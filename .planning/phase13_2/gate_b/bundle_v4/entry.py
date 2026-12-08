#!/usr/bin/env python3
"""Packaged as entry.py at bundle root; platform submission remains external."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--attempt-dir", required=True)
    parser.add_argument("--deadline-unix", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    command = [sys.executable, str(root / "scripts/loopscope/phase13_2/run_bounded.py"),
        "--checkpoint", args.checkpoint, "--attempt-dir", args.attempt_dir,
        "--deadline-unix", args.deadline_unix,
        "--representatives", str(root / "inputs/representatives.jsonl")]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
