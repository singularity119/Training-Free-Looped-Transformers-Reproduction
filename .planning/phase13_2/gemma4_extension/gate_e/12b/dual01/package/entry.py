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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--allocated-gpus", type=int, choices=[16], default=16)
    p.add_argument("--attempt-dir", type=Path, required=True)

    p.add_argument("--prior-root", type=Path, action="append", default=[])
    args = p.parse_args()
    node, leader = node_binding(os.environ)
    if not leader:
        return 0
    root = Path(__file__).resolve().parent
    folder = root / "scripts/loopscope/gemma4_extension"
    sys.path.insert(0, str(folder))
    from acquisition_entry import Supervisor, write_json, gpu_devices, worker_environment
    local = args.attempt_dir / f"node-{node}"
    local.mkdir(parents=True, exist_ok=False)
    supervisor = Supervisor(local, None)
    started = time.monotonic()
    status = {"exit_code": 1, "status": "FAILED", "node": node}
    def interrupted(signum, frame):
        raise InterruptedError(f"signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        write_json(local / "launch.json", {"node": node, "hostname": os.uname().nodename,
            "windows": [[18,22],[19,23]], "allocated_gpus": 16, "batch_size": 1,
            "platform_environment": {k: os.environ.get(k) for k in
                ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")},
            "absolute_deadline_unix": None, "target_gold_loaded": False})
        base_origin = importlib.util.find_spec("torch").origin
        if importlib.metadata.version("torch").split("+")[0] != "2.10.0":
            raise RuntimeError("frozen image Torch mismatch")
        deps = Path(tempfile.mkdtemp(dir="/tmp", prefix="gemma4e_"))
        command = [sys.executable, "-m", "pip", "--isolated", "install", "--no-deps",
            "--only-binary=:all:", "--no-compile", "--target", str(deps),
            "--index-url", "https://mirrors.aliyun.com/pypi/simple/", "-r", str(root / "requirements.txt")]
        supervisor.wait_one(supervisor.launch("dependencies", command, dict(os.environ)), None)
        sys.path.insert(0, str(deps))
        importlib.invalidate_caches()
        if importlib.util.find_spec("torch").origin != base_origin:
            raise RuntimeError("overlay changed vendor Torch")
        import torch
        devices = gpu_devices(os.environ, torch.cuda.device_count())
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(deps), str(root / "src"))),
            PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        staged = deps / args.checkpoint.name
        supervisor.wait_one(supervisor.launch("stage_checkpoint", [sys.executable,
            str(root / "stage_checkpoint.py"), str(args.checkpoint), str(staged), "inf"], env), None)
        start = 18 + node
        children = []
        for index, device in enumerate(devices):
            name = f"worker_{index}"
            command = [sys.executable, str(folder / "seven_worker.py"), "--checkpoint",str(staged),
                       "--manifest", str(root / f"inputs/w{start}.json"), "--inputs", str(root / "inputs/formal.jsonl"),
                       "--window-start", str(start), "--mode","full", "--output-dir", str(local/name),
                       "--worker-index",str(index),"--worker-count","8","--gpu-model","A100"]
            children.append(supervisor.launch(name,command,worker_environment(env,device,16,node)))
        supervisor.wait_all(children)
        status.update(exit_code=0,status="WORKERS_COMPLETE",window_start=start,worker_count=8)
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
