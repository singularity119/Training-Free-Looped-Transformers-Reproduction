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


class MemoryHeadroomError(RuntimeError):
    """A sampled allocated card exceeded the declared experimental memory budget."""


def check_memory_headroom(samples, minimum_fraction=.2):
    require(minimum_fraction == .2, "packed workers retain twenty percent whole-card headroom")
    for item in samples:
        if item["memory_used_mib"] > (1 - minimum_fraction) * item["memory_total_mib"]:
            raise MemoryHeadroomError("whole-card memory headroom below twenty percent: " +
                json.dumps(item, sort_keys=True))


def packing_plan(args):
    path = getattr(args, "packing_plan", None)
    if args.packing == 1:
        require(path is None, "packing one must retain its existing allocator policy")
        return None
    require(args.total_gpus in (6, 8, 16) and args.preflight_specs is None and path is not None,
            "experimental packing requires an explicit authorized formal packing plan")
    from tflt.loopscope.phase12_followup_packing import load_plan
    plan = load_plan(path)
    require(plan["total_cards"] == args.total_gpus and plan["packing"] == args.packing,
            "packing plan card count or worker packing differs from launcher")
    return plan


def topology(env, total_gpus, local_cards=None):
    require(total_gpus in (1, 6, 8, 16), "followup allocation differs from authorized card counts")
    per_node = local_cards if local_cards is not None else (1 if total_gpus == 6 else min(total_gpus, 8))
    require(type(per_node) is int and per_node > 0 and total_gpus % per_node == 0,
            "invalid cards-per-node topology")
    world = int(env.get("WORLD_SIZE", "1"))
    rank, local = int(env.get("RANK", "0")), int(env.get("LOCAL_RANK", "0"))
    require(world == total_gpus and 0 <= rank < world and local == rank % per_node,
            "followup requires the requested rank/card topology")
    if "LOCAL_WORLD_SIZE" in env:
        require(int(env["LOCAL_WORLD_SIZE"]) == per_node, "local card topology differs")
    return rank, local


def select_inventory(raw, mask, expected, gpu_family="H20"):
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
    require(gpu_family in ("H20", "A100"), "unsupported accelerator family")
    low, high = (75, 85) if gpu_family == "A100" else (90, 100)
    require(all(gpu_family in item["name"].upper() and low * 1024 <= item["memory_mib"] <= high * 1024
                for item in selected), "allocation differs from authorized " + gpu_family + " capacity")
    return selected


def node_devices(env, expected, gpu_family="H20"):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.total",
        "--format=csv,noheader,nounits"], text=True, timeout=20)
    devices = select_inventory(raw, env.get("CUDA_VISIBLE_DEVICES"), expected, gpu_family)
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
    if getattr(args, "packing_plan", None) is not None:
        command += ["--packing-plan", str(args.packing_plan)]
    if getattr(args, "population_plan", None) is not None:
        command += ["--population-plan", str(args.population_plan)]
    return command


def launch(args):
    require(args.packing in (1, 2, 3), "followup permits only authorized independent worker packing")
    require((args.preflight_specs is not None) == (args.total_gpus == 1),
            "single GPU is preflight; full acquisition uses the authorized resource profile")
    require(args.preflight_specs is None or args.packing == 1, "initial preflight must use packing one")
    require(args.timeout_seconds > 0, "operational wall envelope must be positive")
    plan = packing_plan(args)
    per_node = plan.get("local_cards", min(args.total_gpus, 8)) if plan else min(args.total_gpus, 8)
    require(getattr(args, "gpus_per_node", None) in (None, per_node),
            "explicit cards per node differ from prepared plan")
    rank, local = topology(os.environ, args.total_gpus, per_node)
    expected_family = plan.get("gpu_family", "H20") if plan else "H20"
    require(getattr(args, "gpu_family", expected_family) == expected_family,
            "accelerator flag differs from prepared resource plan")
    if local:
        print(json.dumps({"event": "PLATFORM_NONLEADER_EXIT", "rank": rank, "local_rank": local}), flush=True)
        return
    node = rank // per_node
    root = args.output_dir / ("node-%02d" % node)
    root.mkdir(parents=True, exist_ok=False)
    began, children, peaks = time.monotonic(), [], {}
    sequence = 0
    interval = 10 if plan is not None else 60
    try:
        devices = node_devices(os.environ, per_node, plan.get("gpu_family", "H20") if plan else "H20")
        uuids = [item["uuid"] for item in devices]
        write_json(root / "topology.json", {"inventory": devices, "world_size": args.total_gpus,
            "local_world_size": per_node, "node_index": node, "packing": args.packing,
            "batch_size": 1, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "packing_plan_status": plan["status"] if plan else None,
            "packing_speedup": plan["speedup"] if plan else None,
            "memory_headroom_guard": {"enabled": plan is not None, "minimum_fraction": .2,
                "sampling_interval_seconds": interval, "continuous_peak_verified": False},
            "target_gold_loaded": False})

        def record_sample(stage):
            nonlocal sequence
            samples = sample_devices(uuids)
            for item in samples:
                peaks[item["uuid"]] = max(peaks.get(item["uuid"], 0), item["memory_used_mib"])
            sequence += 1
            evidence = {"event": "FOLLOWUP_NODE_TELEMETRY", "stage": stage,
                "elapsed_seconds": time.monotonic() - began, "sample_unix_seconds": time.time(),
                "sampling_interval_seconds": interval, "gpu_samples": samples,
                "peak_sampled_memory_used_mib_by_gpu": dict(peaks), "packing": args.packing,
                "minimum_whole_card_headroom_fraction": .2 if plan is not None else None,
                "continuous_peak_verified": False, "target_gold_loaded": False}
            write_json(root / ("telemetry-%06d.json" % sequence), evidence)
            print(json.dumps(evidence), flush=True)
            if plan is not None:
                check_memory_headroom(samples, plan["minimum_whole_card_headroom_fraction"])
            return samples

        if plan is not None:
            # Persist the rejecting sample before starting any additional model process.
            record_sample("before_worker_launch")
        workers = []
        for device_index, device in enumerate(devices):
            worker_rank = node * per_node + device_index
            for slot in range(args.packing):
                output = args.output_dir / ("worker-%02d-slot-%02d" % (worker_rank, slot))
                item = {"rank": worker_rank, "slot": slot, "output_dir": str(output),
                        "device": device["uuid"], "packing": args.packing}
                workers.append(item)
                env = child_environment(os.environ, device["uuid"], worker_rank)
                env["PHASE12_WORKER_SLOT"] = str(slot)
                if plan is not None:
                    from tflt.loopscope.phase12_followup_packing import prepare_environment
                    prepare_environment(plan, environ=env)
                command = worker_command(args, output, worker_rank, slot)
                children.append(subprocess.Popen(command, env=env))
                print(json.dumps({"event": "FOLLOWUP_WORKER_STARTED", **item}), flush=True)
        write_json(root / "workers.json", {"workers": workers, "source_commit": args.source_commit,
            "phase": "preflight" if args.preflight_specs is not None else "formal", "target_gold_loaded": False})
        next_report = time.monotonic() + interval if plan is not None else began
        while True:
            now = time.monotonic()
            if now >= next_report:
                record_sample("workers_active")
                next_report = now + interval
            codes = [child.poll() for child in children]
            require(all(code is None or code == 0 for code in codes), "followup worker failed: " + repr(codes))
            if all(code == 0 for code in codes):
                break
            require(now - began < args.timeout_seconds, "operational worker wall envelope exceeded")
            time.sleep(1)
        samples = record_sample("after_worker_exit") if plan is not None else sample_devices(uuids)
        for item in samples:
            peaks[item["uuid"]] = max(peaks.get(item["uuid"], 0), item["memory_used_mib"])
        if args.preflight_specs is not None:
            require(all(peaks[item["uuid"]] <= .8 * item["memory_mib"] for item in devices),
                    "preflight whole-card sampled peak lacks twenty percent headroom")
        write_json(root / "complete.json", {"status": "WORKERS_COMPLETE", "exit_codes": codes,
            "elapsed_seconds": time.monotonic() - began, "workers": workers, "packing": args.packing,
            "physical_cards": per_node, "total_physical_cards": args.total_gpus,
            "node_index": node, "telemetry_samples": sequence,
            "sampling_interval_seconds": interval, "continuous_peak_verified": False,
            "packing_speedup": plan["speedup"] if plan else None,
            "peak_sampled_memory_used_mib_by_gpu": peaks, "target_gold_loaded": False})
    except BaseException as exc:
        write_json(root / "failure.json", {"status": "FOLLOWUP_LAUNCH_FAILED",
            "exception_type": type(exc).__name__, "reason": str(exc),
            "failure_category": "WHOLE_CARD_MEMORY_HEADROOM" if isinstance(exc, MemoryHeadroomError) else "ENGINEERING",
            "last_closed_telemetry_sequence": sequence, "sampling_interval_seconds": interval,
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
    result.add_argument("--total-gpus", type=int, choices=(1, 6, 8, 16), required=True)
    result.add_argument("--gpu-family", choices=("H20", "A100"), default="H20")
    result.add_argument("--gpus-per-node", type=int, choices=(1, 8))
    result.add_argument("--packing", type=int, choices=(1, 2, 3), default=1)
    result.add_argument("--packing-plan", type=Path,
                        help="explicit prepared experimental allocator/headroom plan; no measured speedup claim")
    result.add_argument("--preflight-specs", type=Path)
    result.add_argument("--selection-file", type=Path)
    result.add_argument("--population-plan", type=Path)
    result.add_argument("--timeout-seconds", type=int, required=True)
    result.add_argument("--source-commit")
    return result


if __name__ == "__main__":
    launch(parser().parse_args())
