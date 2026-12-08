#!/usr/bin/env python3
"""Route one 16-GPU/two-node Lingjing task into two isolated eight-GPU launchers.

The parent prepares node-0 and node-1 with disjoint explicit pair files, their
own experiment.json, runtime.tar.gz and panel.jsonl. Original platform ranks are
preserved in each node's multinode receipts; rank normalization applies only to
the child single-node launcher, never to the global experiment identity.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def node_binding(environment):
    """Use actual platform ranks; only local leaders may launch children."""
    rank, local, world, local_world = (int(environment[key]) for key in
        ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"))
    if world != 16 or local_world != 8 or not 0 <= rank < world or local != rank % local_world:
        raise ValueError("Phase13 multinode requires WORLD_SIZE=16, LOCAL_WORLD_SIZE=8 and consistent ranks")
    return rank // local_world, local == 0


def child_environment(environment, node):
    child = dict(environment)
    child.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="8", LOCAL_WORLD_SIZE="8",
        PHASE13_GLOBAL_RANK=environment["RANK"], PHASE13_GLOBAL_WORLD_SIZE=environment["WORLD_SIZE"],
        PHASE13_NODE_INDEX=str(node))
    return child


def stop_child(child):
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def read_completion(path, timeout_seconds=120, interval_seconds=2):
    """Allow bounded Jindo visibility delay after a successful child exit."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return json.loads(Path(path).read_text())
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"completion receipt not readable after {timeout_seconds}s: {path}; "
                    f"last error: {type(exc).__name__}") from exc
            time.sleep(min(interval_seconds, remaining))


def run(root, environment=None, launcher=None):
    environment = dict(os.environ if environment is None else environment)
    node, leader = node_binding(environment)
    if not leader:
        return
    root = Path(root)
    node_root = root / f"node-{node}"
    receipt_root = node_root / "multinode"
    receipt_root.mkdir(parents=True, exist_ok=False)
    launcher = Path(launcher) if launcher is not None else Path(__file__).with_name("phase13_start.py")
    started = time.monotonic()
    child = None
    previous = {}
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Phase13 multinode received " + signal.Signals(signum).name)
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, interrupted)
    try:
        config = json.loads((node_root / "experiment.json").read_text())
        if config["allocated_gpus"] != 8 or config.get("panel_mode") != "gpqa_full448":
            raise ValueError("each GPQA node must declare eight allocated GPUs and gpqa_full448")
        if not config.get("pairs_file"):
            raise ValueError("each node must have a separately prepared explicit pairs_file")
        if type(config["timeout_seconds"]) is not int or config["timeout_seconds"] <= 0:
            raise ValueError("positive node timeout required")
        forwarded = child_environment(environment, node)
        command = [sys.executable, str(launcher), "--root", str(node_root)]
        keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")
        write_json(receipt_root / "launch.json", {"node_index": node, "hostname": os.uname().nodename,
            "global_allocated_gpus": 16, "node_allocated_gpus": 8,
            "platform_environment": {key: environment.get(key) for key in keys},
            "child_environment": {key: forwarded.get(key) for key in keys},
            "source_commit": config["source_commit"], "command": command,
            "node_root": str(node_root), "target_gold_loaded": False,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        # The child performs its own deadline and worker-group cleanup. The outer
        # allowance only provides time to flush those failure receipts on timeout.
        child = subprocess.Popen(command, env=forwarded, start_new_session=True)
        code = child.wait(timeout=config["timeout_seconds"] + 30)
        if code:
            raise subprocess.CalledProcessError(code, command)
        completion_wait_started = time.monotonic()
        completion = read_completion(node_root / "attempt_complete.json")
        completion_wait_seconds = time.monotonic() - completion_wait_started
        if completion["status"] != "RAW_AND_BLIND_EXTRACTION_COMPLETE":
            raise ValueError("node launcher did not produce a complete attempt receipt")
        write_json(receipt_root / "complete.json", {"status": "NODE_ATTEMPT_COMPLETE",
            "node_index": node, "platform_rank": int(environment["RANK"]),
            "global_world_size": 16, "node_root": str(node_root),
            "source_commit": config["source_commit"], "pair_count": completion["pair_count"],
            "child_exit_code": code, "elapsed_seconds": time.monotonic()-started,
            "completion_visibility_wait_seconds": completion_wait_seconds,
            "target_gold_loaded": False})
    except BaseException as exc:
        stop_child(child)
        write_json(receipt_root / "failure.json", {"status": "NODE_ATTEMPT_FAILED",
            "node_index": node, "platform_rank": int(environment["RANK"]), "global_world_size": 16,
            "exception_type": type(exc).__name__, "reason": str(exc),
            "child_exit_code": None if child is None else child.poll(),
            "elapsed_seconds": time.monotonic()-started, "target_gold_loaded": False})
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
