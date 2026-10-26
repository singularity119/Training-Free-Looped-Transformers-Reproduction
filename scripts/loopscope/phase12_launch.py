#!/usr/bin/env python3
"""Route one independent batch1 worker per authorized GPU, with explicit platform topology."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tflt.loopscope.phase12_data import require
from phase12_worker import write_json


def topology(env, total_gpus):
    require(total_gpus in (1, 16), "Phase12 supports one smoke or sixteen formal GPUs")
    per_node = 1 if total_gpus == 1 else 8
    if total_gpus == 1 and "WORLD_SIZE" not in env:
        return 0, 0, 0, per_node
    require(int(env["WORLD_SIZE"]) == total_gpus, "platform world size differs from requested GPU count")
    rank, local = int(env["RANK"]), int(env["LOCAL_RANK"])
    require(0 <= rank < total_gpus and local == rank % per_node, "unexpected platform rank topology")
    if "LOCAL_WORLD_SIZE" in env:
        require(int(env["LOCAL_WORLD_SIZE"]) == per_node, "platform cards per node differs")
    return rank, local, rank // per_node, per_node


def child_environment(env, device, worker_rank):
    child = dict(env)
    for key in list(child):
        if key.startswith("TORCHELASTIC_") or key in {"RANK", "LOCAL_RANK", "WORLD_SIZE",
                "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}:
            child.pop(key)
    child.update(CUDA_VISIBLE_DEVICES=str(device), PHASE12_WORKER_RANK=str(worker_rank),
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    return child


def node_devices(env, expected, gpu_family="H20"):
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.total",
        "--format=csv,noheader,nounits"], text=True)
    devices = [tuple(part.strip() for part in line.split(",")) for line in inventory.splitlines() if line.strip()]
    require(devices and all(len(row) == 3 and row[0].startswith("GPU-") and gpu_family in row[1].upper()
                           for row in devices), "allocation is not the requested GPU inventory")
    mask = env.get("CUDA_VISIBLE_DEVICES")
    visible = [part.strip() for part in mask.split(",")] if mask is not None else [row[0] for row in devices]
    require(len(visible) == expected and len(set(visible)) == expected and all(visible),
            "node leader must see the complete distinct node GPU allocation")
    if mask is None:
        require(len(devices) == expected, "unmasked GPU inventory differs from requested node allocation")
    count = int(subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                                      text=True, env=dict(env)).strip())
    require(count == expected, "CUDA count differs from node topology")
    return visible, {"cuda_visible_devices": mask, "inventory": [
        {"uuid": row[0], "name": row[1], "memory_mib": int(row[2])} for row in devices],
        "cuda_device_count": count, "worker_devices": visible}


def launch(args):
    rank, local, node, per_node = topology(os.environ, args.total_gpus)
    require(args.synthetic == (args.total_gpus == 1), "single GPU is synthetic smoke; formal uses sixteen")
    require(not args.synthetic or args.timeout_seconds < 1800, "smoke timeout must be below thirty minutes")
    if local != 0:
        print(json.dumps({"status": "PLATFORM_NONLEADER_EXIT", "rank": rank, "local_rank": local}), flush=True)
        return
    root = args.output_dir / ("node-%02d" % node)
    root.mkdir(parents=True, exist_ok=False)
    devices, evidence = node_devices(os.environ, per_node, getattr(args, "gpu_family", "H20"))
    write_json(root / "topology.json", {**evidence, "outer_rank": rank, "local_rank": local,
        "node_index": node, "world_size": args.total_gpus, "per_node": per_node,
        "packing": 1, "target_gold_loaded": False})
    children, logs = [], []
    began = time.monotonic()
    try:
        for i, device in enumerate(devices):
            worker_rank = node * per_node + i
            output = args.output_dir / ("worker-%02d" % worker_rank)
            cmd = [sys.executable, str(Path(__file__).with_name("phase12_worker.py")),
                "--inference-dir", str(args.inference_dir), "--model-dir", str(args.model_dir),
                "--output-dir", str(output), "--rank", str(worker_rank), "--world-size", str(args.total_gpus),
                "--gpu-family", getattr(args, "gpu_family", "H20")]
            if args.source_commit:
                cmd += ["--source-commit", args.source_commit]
            if args.selection_file is not None:
                cmd += ["--selection-file", str(args.selection_file)]
            if args.synthetic:
                cmd += ["--synthetic", "--synthetic-max-new-tokens", str(args.synthetic_max_new_tokens),
                        "--synthetic-min-new-tokens", str(args.synthetic_min_new_tokens)]
                if args.cells:
                    cmd += ["--cells", args.cells]
            log = (root / ("worker-%02d.log" % worker_rank)).open("x")
            logs.append(log)
            children.append(subprocess.Popen(cmd, env=child_environment(os.environ, device, worker_rank),
                                             stdout=log, stderr=subprocess.STDOUT))
        while True:
            exit_codes = [child.poll() for child in children]
            require(all(code is None or code == 0 for code in exit_codes),
                    "one or more independent workers failed: " + repr(exit_codes))
            if all(code == 0 for code in exit_codes):
                break
            require(time.monotonic() - began < args.timeout_seconds, "worker wall-time envelope exceeded")
            time.sleep(1)
        write_json(root / "complete.json", {"status": "WORKERS_COMPLETE", "exit_codes": exit_codes,
            "elapsed_seconds": time.monotonic() - began, "worker_ranks": list(range(node * per_node, (node + 1) * per_node)),
            "target_gold_loaded": False})
    except BaseException as exc:
        write_json(root / "failure.json", {"status": "LAUNCH_FAILED", "exception_type": type(exc).__name__,
            "reason": str(exc), "elapsed_seconds": time.monotonic() - began,
            "child_exit_codes": [child.poll() for child in children], "target_gold_loaded": False})
        raise
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            if child.poll() is None:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for log in logs:
            log.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for key in ("inference-dir", "model-dir", "output-dir"):
        result.add_argument("--" + key, type=Path, required=True)
    result.add_argument("--total-gpus", type=int, choices=(1, 16), required=True)
    result.add_argument("--synthetic", action="store_true")
    result.add_argument("--synthetic-max-new-tokens", type=int, default=64)
    result.add_argument("--synthetic-min-new-tokens", type=int, default=0)
    result.add_argument("--cells")
    result.add_argument("--selection-file", type=Path)
    result.add_argument("--timeout-seconds", type=int, required=True)
    result.add_argument("--source-commit")
    result.add_argument("--gpu-family", choices=("H20", "A100"), default="H20")
    return result


if __name__ == "__main__":
    launch(parser().parse_args())
