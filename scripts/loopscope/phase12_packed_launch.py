#!/usr/bin/env python3
"""Run missing-only, independent batch1 slots on the frozen sixteen A100 ranks."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from phase12_launch import child_environment, node_devices, topology
from phase12_worker import select_work, write_json
from tflt.loopscope.phase12_data import require
from tflt.loopscope.phase12_pipeline import CELLS, load_inputs


def sample_devices():
    """Read whole-card use, including every independent process on each GPU."""
    raw = subprocess.check_output(["nvidia-smi",
        "--query-gpu=uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    samples = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = [part.strip() for part in line.split(",")]
        require(len(fields) == 4 and fields[0].startswith("GPU-"), "invalid whole-card telemetry row")
        used, total, utilization = map(float, fields[1:])
        require(all(math.isfinite(value) for value in (used, total, utilization)) and
                0 <= used <= total and total > 0 and 0 <= utilization <= 100,
                "invalid whole-card telemetry values")
        samples.append({"uuid": fields[0], "memory_used_mib": used, "memory_total_mib": total,
                        "utilization_gpu_percent": utilization})
    require(len(samples) == 8 and len({item["uuid"] for item in samples}) == 8,
            "whole-card telemetry must contain eight distinct GPUs")
    return samples


def slot_assignments(rows, selection, packing):
    """Partition only declared missing pairs, retaining their physical rank."""
    require(type(packing) is int and 1 <= packing <= 4, "packing must be between one and four")
    require(isinstance(selection, list), "missing-only selection must be a list")
    slots = []
    for rank in range(16):
        work = select_work(rows, 16, rank, CELLS, selection)
        for slot in range(packing):
            pairs = [{"canonical_index": item["canonical_index"], "cell_key": item["cell_key"]}
                     for item in work[slot::packing]]
            if pairs:
                slots.append({"rank": rank, "slot": slot, "selection": pairs})
    require(sum(len(item["selection"]) for item in slots) == len(selection),
            "packed assignment does not cover the complete missing selection")
    return slots


def launch(args):
    rank, local, node, per_node = topology(os.environ, 16)
    require(args.total_gpus == 16 and args.gpu_family == "A100", "packed formal execution requires sixteen A100s")
    require(args.timeout_seconds > 0, "worker wall-time bound must be positive")
    if local != 0:
        print(json.dumps({"event": "PLATFORM_NONLEADER_EXIT", "rank": rank, "local_rank": local}), flush=True)
        return
    rows = load_inputs(args.inference_dir, formal=True)
    selection = json.loads(args.selection_file.read_text())
    all_slots = slot_assignments(rows, selection, args.packing)
    slots = [item for item in all_slots if item["rank"] // per_node == node]
    root = args.output_dir / ("node-%02d" % node)
    root.mkdir(parents=True, exist_ok=False)
    children = []
    peaks = {}
    telemetry_sequence = 0
    began = time.monotonic()
    try:
        devices, inventory = node_devices(os.environ, per_node, args.gpu_family)
        write_json(root / "topology.json", {**inventory, "outer_rank": rank, "local_rank": local,
            "node_index": node, "world_size": 16, "per_node": per_node,
            "packing": args.packing, "batch_size": 1, "target_gold_loaded": False})
        worker_manifest = []
        for item in slots:
            physical_rank, slot = item["rank"], item["slot"]
            label = "worker-%02d-slot-%02d" % (physical_rank, slot)
            output = args.output_dir / label
            selection_file = root / (label + "-selection.json")
            write_json(selection_file, item["selection"])
            worker_manifest.append({"rank": physical_rank, "slot": slot, "packing": args.packing,
                "assigned_count": len(item["selection"]), "selection_file": str(selection_file),
                "output_dir": str(output), "records_glob": str(output / "records/record-*.jsonl"),
                "device": str(devices[physical_rank % per_node])})
        write_json(root / "workers.json", {"workers": worker_manifest,
            "assigned_count": sum(item["assigned_count"] for item in worker_manifest),
            "empty_slots_skipped": per_node * args.packing - len(worker_manifest),
            "source_commit": args.source_commit, "target_gold_loaded": False})
        for item in worker_manifest:
            command = [sys.executable, str(Path(__file__).with_name("phase12_worker.py")),
                "--inference-dir", str(args.inference_dir), "--model-dir", str(args.model_dir),
                "--output-dir", item["output_dir"], "--rank", str(item["rank"]),
                "--world-size", "16", "--gpu-family", args.gpu_family,
                "--packing", str(args.packing), "--slot", str(item["slot"]),
                "--selection-file", item["selection_file"]]
            if args.source_commit:
                command += ["--source-commit", args.source_commit]
            env = child_environment(os.environ, item["device"], item["rank"])
            env["PHASE12_WORKER_SLOT"] = str(item["slot"])
            # Inherit platform stdout: do not trap progress inside an unclosed Jindo log.
            children.append(subprocess.Popen(command, env=env))
            print(json.dumps({"event": "PACKED_WORKER_STARTED", "node_index": node,
                **item, "batch_size": 1}), flush=True)
        next_report = began
        while True:
            now = time.monotonic()
            if now >= next_report:
                samples = sample_devices()
                for sample in samples:
                    uuid = sample["uuid"]
                    peaks[uuid] = max(peaks.get(uuid, 0), sample["memory_used_mib"])
                telemetry_sequence += 1
                snapshot = {"event": "PACKED_NODE_TELEMETRY", "node_index": node,
                    "elapsed_seconds": now - began, "sample_unix_seconds": time.time(),
                    "packing": args.packing, "gpu_samples": samples,
                    "peak_sampled_memory_used_mib_by_gpu": dict(peaks),
                    "max_sampled_memory_used_mib": max(peaks.values()),
                    "sampling_interval_seconds": 60, "target_gold_loaded": False}
                write_json(root / ("telemetry-%06d.json" % telemetry_sequence), snapshot)
                print(json.dumps(snapshot), flush=True)
                next_report = now + 60
            codes = [child.poll() for child in children]
            require(all(code is None or code == 0 for code in codes),
                    "one or more packed workers failed: " + repr(codes))
            if all(code == 0 for code in codes):
                break
            now = time.monotonic()
            require(now - began < args.timeout_seconds, "packed worker wall-time envelope exceeded")
            time.sleep(min(1, max(.01, args.timeout_seconds - (now - began))))
        write_json(root / "complete.json", {"status": "WORKERS_COMPLETE", "exit_codes": codes,
            "elapsed_seconds": time.monotonic() - began, "packing": args.packing,
            "telemetry_samples": telemetry_sequence, "peak_sampled_memory_used_mib_by_gpu": peaks,
            "workers": worker_manifest, "assigned_count": sum(item["assigned_count"] for item in worker_manifest),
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


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for key in ("inference-dir", "model-dir", "output-dir", "selection-file"):
        result.add_argument("--" + key, type=Path, required=True)
    result.add_argument("--total-gpus", type=int, choices=(16,), default=16)
    result.add_argument("--packing", type=int, choices=(1, 2, 3, 4), required=True)
    result.add_argument("--timeout-seconds", type=int, required=True)
    result.add_argument("--source-commit")
    result.add_argument("--gpu-family", choices=("A100",), default="A100")
    return result


if __name__ == "__main__":
    launch(parser().parse_args())
