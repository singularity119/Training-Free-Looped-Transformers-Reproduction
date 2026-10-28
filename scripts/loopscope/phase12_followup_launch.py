#!/usr/bin/env python3
"""Independent one-device H20 workers for the new five-benchmark acquisition."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from phase12_launch import child_environment
from phase12_worker import write_json
from tflt.loopscope.phase12_data import require


def topology(env, total_gpus):
    require(total_gpus in (1, 8), "followup allocation must contain one preflight or eight formal H20s")
    world = int(env.get("WORLD_SIZE", "1"))
    rank, local = int(env.get("RANK", "0")), int(env.get("LOCAL_RANK", "0"))
    require(world == total_gpus and 0 <= rank < world and local == rank,
            "followup requires one node with the requested rank/card count")
    if "LOCAL_WORLD_SIZE" in env:
        require(int(env["LOCAL_WORLD_SIZE"]) == total_gpus, "local card topology differs")
    return rank, local


def select_inventory(raw, mask, expected):
    """Resolve the actual UUIDs before handing exactly one device to each child."""
    inventory = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        require(len(parts) == 3 and parts[0].startswith("GPU-"), "invalid GPU inventory row")
        inventory.append({"uuid": parts[0], "name": parts[1], "memory_mib": int(parts[2])})
    require(len({item["uuid"] for item in inventory}) == len(inventory), "duplicate GPU UUID")
    if mask is None:
        selected = inventory
    else:
        selectors = [part.strip() for part in mask.split(",")]
        require(len(selectors) == expected and len(set(selectors)) == expected,
                "visible GPU mask count differs from requested allocation")
        selected = []
        for selector in selectors:
            if selector.isdigit():
                require(int(selector) < len(inventory), "visible GPU index outside inventory")
                selected.append(inventory[int(selector)])
            else:
                matches = [item for item in inventory if item["uuid"] == selector]
                require(len(matches) == 1, "visible GPU UUID outside inventory")
                selected.append(matches[0])
    require(len(selected) == expected and len({item["uuid"] for item in selected}) == expected,
            "allocation is not the requested distinct GPU set")
    require(all("H20" in item["name"].upper() and 90 * 1024 <= item["memory_mib"] <= 100 * 1024
                for item in selected), "allocation differs from authorized H20 96G family")
    return selected


def node_devices(env, expected):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.total",
        "--format=csv,noheader,nounits"], text=True, timeout=20)
    devices = select_inventory(raw, env.get("CUDA_VISIBLE_DEVICES"), expected)
    count = int(subprocess.check_output([sys.executable, "-c",
        "import torch; print(torch.cuda.device_count())"], text=True, env=dict(env), timeout=60).strip())
    require(count == expected, "CUDA visible device count differs from allocation")
    return devices


def sample_devices(uuids):
    raw = subprocess.check_output(["nvidia-smi",
        "--query-gpu=uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=20)
    samples = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = [part.strip() for part in line.split(",")]
        require(len(fields) == 4, "invalid whole-card telemetry row")
        if fields[0] not in uuids:
            continue
        used, total, utilization = map(float, fields[1:])
        require(all(math.isfinite(x) for x in (used, total, utilization)) and
                0 <= used <= total and total > 0 and 0 <= utilization <= 100,
                "invalid whole-card telemetry values")
        samples.append({"uuid": fields[0], "memory_used_mib": used, "memory_total_mib": total,
                        "utilization_gpu_percent": utilization})
    require({item["uuid"] for item in samples} == set(uuids), "allocated telemetry GPU missing")
    return samples


def worker_command(args, output, rank, slot):
    command = [sys.executable, str(Path(__file__).with_name("phase12_followup_worker.py")),
        "--inference-dir", str(args.inference_dir), "--model-dir", str(args.model_dir),
        "--output-dir", str(output), "--rank", str(rank), "--world-size", str(args.total_gpus),
        "--packing", str(args.packing), "--slot", str(slot)]
    if args.source_commit:
        command += ["--source-commit", args.source_commit]
    if args.selection_file is not None:
        command += ["--selection-file", str(args.selection_file)]
    if args.preflight_specs is not None:
        command += ["--preflight-specs", str(args.preflight_specs)]
    return command


def launch(args):
    rank, local = topology(os.environ, args.total_gpus)
    require(args.packing in (1, 2), "followup permits independent packing one or two only")
    require((args.preflight_specs is not None) == (args.total_gpus == 1),
            "single GPU is preflight; full acquisition uses eight GPUs")
    require(args.preflight_specs is None or args.packing == 1, "initial preflight must use packing one")
    require(args.timeout_seconds > 0, "operational wall envelope must be positive")
    if local:
        print(json.dumps({"event": "PLATFORM_NONLEADER_EXIT", "rank": rank, "local_rank": local}), flush=True)
        return
    root = args.output_dir / "node-00"
    root.mkdir(parents=True, exist_ok=False)
    began, children, peaks = time.monotonic(), [], {}
    sequence = 0
    try:
        devices = node_devices(os.environ, args.total_gpus)
        uuids = [item["uuid"] for item in devices]
        write_json(root / "topology.json", {"inventory": devices, "world_size": args.total_gpus,
            "local_world_size": args.total_gpus, "node_index": 0, "packing": args.packing,
            "batch_size": 1, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "target_gold_loaded": False})
        workers = []
        for worker_rank, device in enumerate(devices):
            for slot in range(args.packing):
                output = args.output_dir / ("worker-%02d-slot-%02d" % (worker_rank, slot))
                item = {"rank": worker_rank, "slot": slot, "output_dir": str(output),
                        "device": device["uuid"], "packing": args.packing}
                workers.append(item)
                env = child_environment(os.environ, device["uuid"], worker_rank)
                env["PHASE12_WORKER_SLOT"] = str(slot)
                command = worker_command(args, output, worker_rank, slot)
                children.append(subprocess.Popen(command, env=env))
                print(json.dumps({"event": "FOLLOWUP_WORKER_STARTED", **item}), flush=True)
        write_json(root / "workers.json", {"workers": workers, "source_commit": args.source_commit,
            "phase": "preflight" if args.preflight_specs is not None else "formal", "target_gold_loaded": False})
        next_report = began
        while True:
            now = time.monotonic()
            if now >= next_report:
                samples = sample_devices(uuids)
                for item in samples:
                    peaks[item["uuid"]] = max(peaks.get(item["uuid"], 0), item["memory_used_mib"])
                sequence += 1
                evidence = {"event": "FOLLOWUP_NODE_TELEMETRY", "elapsed_seconds": now - began,
                    "sample_unix_seconds": time.time(), "sampling_interval_seconds": 60,
                    "gpu_samples": samples, "peak_sampled_memory_used_mib_by_gpu": dict(peaks),
                    "packing": args.packing, "target_gold_loaded": False}
                write_json(root / ("telemetry-%06d.json" % sequence), evidence)
                print(json.dumps(evidence), flush=True)
                next_report = now + 60
            codes = [child.poll() for child in children]
            require(all(code is None or code == 0 for code in codes), "followup worker failed: " + repr(codes))
            if all(code == 0 for code in codes):
                break
            require(now - began < args.timeout_seconds, "operational worker wall envelope exceeded")
            time.sleep(1)
        samples = sample_devices(uuids)
        for item in samples:
            peaks[item["uuid"]] = max(peaks.get(item["uuid"], 0), item["memory_used_mib"])
        if args.preflight_specs is not None:
            require(all(peaks[item["uuid"]] <= .8 * item["memory_mib"] for item in devices),
                    "preflight whole-card sampled peak lacks twenty percent headroom")
        write_json(root / "complete.json", {"status": "WORKERS_COMPLETE", "exit_codes": codes,
            "elapsed_seconds": time.monotonic() - began, "workers": workers, "packing": args.packing,
            "physical_cards": args.total_gpus, "telemetry_samples": sequence,
            "peak_sampled_memory_used_mib_by_gpu": peaks, "target_gold_loaded": False})
    except BaseException as exc:
        write_json(root / "failure.json", {"status": "FOLLOWUP_LAUNCH_FAILED",
            "exception_type": type(exc).__name__, "reason": str(exc),
            "elapsed_seconds": time.monotonic() - began,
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


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for key in ("inference-dir", "model-dir", "output-dir"):
        result.add_argument("--" + key, type=Path, required=True)
    result.add_argument("--total-gpus", type=int, choices=(1, 8), required=True)
    result.add_argument("--packing", type=int, choices=(1, 2), default=1)
    result.add_argument("--preflight-specs", type=Path)
    result.add_argument("--selection-file", type=Path)
    result.add_argument("--timeout-seconds", type=int, required=True)
    result.add_argument("--source-commit")
    return result


if __name__ == "__main__":
    launch(parser().parse_args())
