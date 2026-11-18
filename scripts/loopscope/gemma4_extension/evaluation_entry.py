#!/usr/bin/env python3
"""Gemma E4B Gate E two-node supervisor: real admission precedes formal workers."""
import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import tempfile


def node_binding(env):
    rank, local, world, local_world = (int(env[k]) for k in
        ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"))
    if world != 16 or local_world != 8 or not 0 <= rank < 16 or local != rank % 8:
        raise ValueError("Gate E requires two eight-GPU nodes")
    return rank // 8, local == 0


def read_when_ready(path, failure_paths, deadline):
    while time.time() < deadline:
        for failure in failure_paths:
            try:
                state = json.loads(failure.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if state.get("exit_code", 0):
                raise RuntimeError(f"peer failed: {failure}")
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(2)
    raise TimeoutError(f"deadline waiting for {path}")


def packing_candidates(peak, total):
    # Include driver/context headroom independently of allocator measurements.
    return [n for n in (2, 4) if n * (peak + 1024**3) <= total * .80]


def worker_command(root, args, mode, output, index=0, count=1):
    cmd = [sys.executable, str(root / "scripts/loopscope/gemma4_extension/evaluation_worker.py"),
           "--checkpoint", str(args.checkpoint), "--manifest", str(root / "inputs/manifest.json"),
           "--inputs", str(root / "inputs/formal.jsonl"), "--window-start", str(args.window_start),
           "--mode", mode, "--output-dir", str(output),
           "--worker-index", str(index), "--worker-count", str(count)]
    cmd.extend(["--gpu-model", getattr(args, "gpu_model", "A100")])
    for prior in args.prior_root:
        cmd.extend(["--prior-root", str(prior)])
    if mode == "full":
        cmd.extend(["--prior-root", str(args.attempt_dir / "node-0/admission")])
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--allocated-gpus", type=int, choices=[16], default=16)
    p.add_argument("--attempt-dir", type=Path, required=True)
    p.add_argument("--window-start", type=int, choices=[17], default=17)
    p.add_argument("--deadline-unix", type=float, required=True)
    p.add_argument("--prior-root", type=Path, action="append", default=[])
    args = p.parse_args()
    if not math.isfinite(args.deadline_unix) or args.deadline_unix <= time.time():
        raise ValueError("finite future absolute deadline required")
    node, leader = node_binding(os.environ)
    if not leader:
        return 0
    root = Path(__file__).resolve().parent
    folder = root / "scripts/loopscope/gemma4_extension"
    sys.path.insert(0, str(folder))
    from acquisition_entry import Supervisor, write_json, gpu_devices, worker_environment
    local = args.attempt_dir / f"node-{node}"
    local.mkdir(parents=True, exist_ok=False)
    supervisor = Supervisor(local, args.deadline_unix)
    started = time.monotonic()
    status = {"exit_code": 1, "status": "FAILED", "node": node}
    def interrupted(signum, frame):
        raise InterruptedError(f"signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        write_json(local / "launch.json", {"node": node, "hostname": os.uname().nodename,
            "window_start": args.window_start, "allocated_gpus": 16, "batch_size": 1,
            "platform_environment": {k: os.environ.get(k) for k in
                ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")},
            "absolute_deadline_unix": args.deadline_unix, "target_gold_loaded": False})
        base_origin = importlib.util.find_spec("torch").origin
        if importlib.metadata.version("torch").split("+")[0] != "2.10.0":
            raise RuntimeError("frozen image Torch mismatch")
        deps = Path(tempfile.mkdtemp(dir="/tmp", prefix="gemma4e_"))
        command = [sys.executable, "-m", "pip", "--isolated", "install", "--no-deps",
            "--only-binary=:all:", "--no-compile", "--target", str(deps),
            "--index-url", "https://mirrors.aliyun.com/pypi/simple/", "-r", str(root / "requirements.txt")]
        supervisor.wait_one(supervisor.launch("dependencies", command, dict(os.environ)), 180)
        sys.path.insert(0, str(deps))
        importlib.invalidate_caches()
        if importlib.util.find_spec("torch").origin != base_origin:
            raise RuntimeError("overlay changed vendor Torch")
        import torch
        devices = gpu_devices(os.environ, torch.cuda.device_count())
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(deps), str(root / "src"))),
            PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        def launch(name, mode, device, index=0, count=1):
            return supervisor.launch(name, worker_command(root, args, mode, local / name, index, count),
                worker_environment(env, device, 16, node))
        ready = args.attempt_dir / "node-0/formal_admission.json"
        if node == 0:
            # Short functional preflight has its own strict less-than-30min bound.
            supervisor.wait_one(launch("preflight", "preflight", devices[0]),
                max(0, 1770 - (time.monotonic() - started)))
            supervisor.wait_one(launch("admission", "admission", devices[0]), 7200)
            measured = json.loads((local / "admission/admission.json").read_text())
            if measured["status"] != "ADMISSION_COMPLETE":
                raise RuntimeError("long-shape admission did not complete")
            candidates = packing_candidates(measured["peak_reserved_bytes"], measured["total_memory_bytes"])
            trials = []
            for packing in [1] + candidates:
                trial_started = time.monotonic()
                children = [launch(f"packing_{packing}_{i}", "packing_probe", devices[0])
                            for i in range(packing)]
                try:
                    supervisor.wait_all(children)
                except RuntimeError:
                    failures = [local / f"packing_{packing}_{i}/failure.json" for i in range(packing)]
                    errors = [json.loads(f.read_text()) for f in failures if f.exists()]
                    if trials and errors and all(e.get("oom") for e in errors):
                        write_json(local / f"packing_{packing}_rejected.json", {
                            "reason": "measured_OOM", "failures": errors,
                            "action": "retain_failed_probe_and_use_successful_lower_packing"})
                        break
                    raise
                trial_seconds = time.monotonic() - trial_started
                records = [json.loads((local / f"packing_{packing}_{i}/packing_probe.json").read_text())
                           for i in range(packing)]
                if any(r["status"] != "PACKING_PROBE_COMPLETE" for r in records):
                    raise RuntimeError("packing shape incomplete")
                throughput = sum(r["shape"]["forced_prediction_steps"] for r in records) / trial_seconds
                trials.append({"packing": packing, "aggregate_tokens_per_second": throughput,
                               "wall_seconds_including_startup": trial_seconds, "records": records})
            selected = max(trials, key=lambda r: r["aggregate_tokens_per_second"])
            packing = selected["packing"]
            # Full-budget estimate from observed throughput, plus practical queue/runtime margin.
            estimated = 38574 * 8192 / (16 * selected["aggregate_tokens_per_second"])
            runtime_deadline = min(args.deadline_unix, time.time() + estimated * 1.5 + 7200)
            write_json(ready, {"status": "ADMITTED", "packing": packing, "workers": 16 * packing,
                "trials": trials, "single_worker": measured, "selected_packing_oom_count": 0,
                "estimated_full_budget_seconds": estimated, "deadline_unix": runtime_deadline,
                "deadline_basis": "measured same-GPU long-shape throughput, all 38574 x 8192 budget, 1.5 margin +2h"})
        admission = read_when_ready(ready, [args.attempt_dir / "node-0/status.json"], args.deadline_unix)
        if admission["status"] != "ADMITTED":
            raise RuntimeError("formal admission missing")
        supervisor.deadline = admission["deadline_unix"]
        packing, count = admission["packing"], admission["workers"]
        children = []
        for device_index, device in enumerate(devices):
            for slot in range(packing):
                index = (node * 8 + device_index) * packing + slot
                children.append(launch(f"worker_{index}", "full", device, index, count))
        supervisor.wait_all(children)
        status.update(exit_code=0, status="WORKERS_COMPLETE", packing=packing, worker_count=count)
    except BaseException as error:
        status.update(error_type=type(error).__name__, error=str(error))
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        status.update(children=supervisor.close(), elapsed_seconds=time.monotonic() - started,
                      platform_release_verified=False)
        write_json(local / "status.json", status)
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
