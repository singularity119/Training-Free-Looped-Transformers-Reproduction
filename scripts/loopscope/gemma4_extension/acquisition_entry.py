#!/usr/bin/env python3
"""Gemma Gate C node supervisor, packaged at bundle root as entry.py.

Node zero first establishes long-shape admission. Only then does each node launch
eight independent batch-one workers. The absolute deadline bounds this process tree, not
the platform allocation or release time.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tempfile


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def platform_ranks(environment):
    return {name: int(environment[name]) for name in
            ("RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK") if name in environment}


def node_binding(environment, allocated_gpus):
    """Lingjing starts each node leader at global rank 0 or 8, not node rank 1.

    Same topology as the successful phase13_multinode_start entry. Nonleader
    platform processes exit before touching shared output paths.
    """
    if allocated_gpus not in (8, 16):
        raise ValueError("requires one or two eight-GPU nodes")
    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
    if allocated_gpus == 8 and not any(key in environment for key in keys):
        return 0, True
    rank, local, world, local_world = (int(environment[key]) for key in keys)
    if (world != allocated_gpus or local_world != 8 or not 0 <= rank < world
            or local != rank % 8):
        raise ValueError("platform topology differs from the requested eight-GPU nodes")
    return rank // 8, local == 0


def admission_root(args):
    return (args.attempt_dir / "node-0" if getattr(args, "allocated_gpus", 8) == 16
            else args.attempt_dir) / "admission"


def gpu_devices(environment, actual_count):
    if actual_count != 8:
        raise RuntimeError(f"Gate C requires eight visible GPUs; observed {actual_count}")
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    devices = [str(index) for index in range(8)] if visible is None else [
        item.strip() for item in visible.split(",")]
    if len(devices) != 8 or any(not item for item in devices) or len(set(devices)) != 8:
        raise RuntimeError("expected eight distinct platform CUDA_VISIBLE_DEVICES entries")
    return devices


def remaining_timeout(deadline_unix, now_unix, cap=None):
    if not math.isfinite(deadline_unix):
        raise ValueError("finite absolute deadline required")
    remaining = max(0.0, deadline_unix - now_unix - 5.0)
    return remaining if cap is None else min(remaining, cap)


def worker_command(root, args, *, mode, index, output_dir):
    command = [sys.executable, str(root / "scripts/loopscope/gemma4_extension/acquisition.py"),
        "--checkpoint", str(args.checkpoint),
        "--calibration", str(root / "inputs/calibration.jsonl"),
        "--output-dir", str(output_dir), "--model", args.model,
        "--worker-index", str(index), "--worker-count", str(getattr(args, "allocated_gpus", 8)), "--mode", mode]
    prior_roots = list(args.prior_root)
    if mode == "full":
        prior_roots.append(admission_root(args))
    for prior in prior_roots:
        command.extend(["--prior-root", str(prior)])
    return command


def worker_environment(base, device, allocated_gpus=8, node=0):
    # These workers are independent single-GPU processes, not distributed ranks.
    env = {key: value for key, value in base.items() if not key.startswith("TORCHELASTIC_")
           and key not in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                           "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                           "OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "OMPI_COMM_WORLD_SIZE"}}
    return dict(env, CUDA_VISIBLE_DEVICES=device,
                G4_PLATFORM_CUDA_VISIBLE_DEVICES=base.get("CUDA_VISIBLE_DEVICES", "unset"),
                G4_PLATFORM_RANK=base.get("RANK", "unset"), G4_NODE_INDEX=str(node),
                G4_ALLOCATED_GPUS=str(allocated_gpus))


def wait_for_admission(path, node_zero_status, deadline):
    """Bounded shared-Jindo barrier; tolerate only visibility/partial-write delay."""
    while remaining_timeout(deadline, time.time()) > 0:
        try:
            admission = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            admission = None
        if admission is not None:
            if admission.get("status") != "ADMISSION_COMPLETE":
                raise RuntimeError("node zero did not close long-shape admission")
            return admission
        try:
            state = json.loads(node_zero_status.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            state = None
        if state is not None and state.get("exit_code", 0) != 0:
            raise RuntimeError("node zero failed before shared admission")
        time.sleep(2)
    raise TimeoutError("absolute deadline waiting for node-zero admission")


def stop_children(children):
    active = [child for child in children if child.poll() is None]
    for child in active:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    grace_end = time.monotonic() + 5
    for child in active:
        try:
            child.wait(timeout=max(0.0, grace_end - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for child in active:
        child.wait()


class Supervisor:
    def __init__(self, root, deadline):
        self.root, self.deadline = root, deadline
        self.children, self.logs, self.attempts = [], [], []

    def launch(self, name, command, env):
        if remaining_timeout(self.deadline, time.time()) <= 0:
            raise TimeoutError("absolute entry deadline expired before child start")
        log = (self.root / (name + ".log")).open("x", buffering=1)
        self.logs.append(log)
        child = subprocess.Popen(command, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append(child)
        record = {"name": name, "pid": child.pid, "command": command,
                  "started_unix": time.time(), "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES")}
        self.attempts.append((child, record))
        write_json(self.root / (name + "_launch.json"), record)
        return child

    def wait_one(self, child, cap):
        timeout = remaining_timeout(self.deadline, time.time(), cap)
        if timeout <= 0:
            raise TimeoutError("absolute deadline expired")
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("child exceeded stage or absolute deadline") from error
        if code:
            raise RuntimeError(f"child pid {child.pid} exited {code}")

    def wait_all(self, children):
        while True:
            codes = [child.poll() for child in children]
            # An isolated shard failure does not invalidate its healthy peers.
            # Let them finish and retain valid per-identity records for retry.
            if all(code is not None for code in codes):
                if any(code != 0 for code in codes):
                    raise RuntimeError(f"full workers finished with failures; exit codes {codes}")
                return
            if remaining_timeout(self.deadline, time.time()) <= 0:
                raise TimeoutError("absolute acquisition deadline expired")
            time.sleep(1)

    def close(self):
        stop_children(self.children)
        for log in self.logs:
            log.flush()
            log.close()
        return [{**record, "exit_code": child.returncode} for child, record in self.attempts]


def run(args, root, supervisor, node):
    admission_end = time.monotonic() + 1770
    torch_spec = importlib.util.find_spec("torch")
    base = {"python": sys.version, "torch_version": importlib.metadata.version("torch"),
            "torch_origin": None if torch_spec is None else torch_spec.origin,
            "installation_scope": "fresh /tmp overlay; vendor Torch/CUDA unchanged"}
    write_json(supervisor.root / "base_environment.json", base)
    if sys.version_info < (3, 11) or base["torch_version"].split("+")[0] != "2.10.0":
        raise RuntimeError("requires image Python>=3.11 and original Torch2.10.0")
    deps = Path(tempfile.mkdtemp(dir="/tmp", prefix="gemma4c_"))
    # Same isolated installation path and flags as successful Gemma B attempt02.
    command = [sys.executable, "-m", "pip", "--isolated", "install", "--no-deps",
        "--only-binary=:all:", "--no-compile", "--target", str(deps),
        "--index-url", "https://mirrors.aliyun.com/pypi/simple/",
        "-r", str(root / "requirements.txt")]
    write_json(supervisor.root / "dependency_install.json", {
        "command": command, "timeout_seconds": 180, "included_in_absolute_deadline": True,
        "local_dependency_dir": str(deps)})
    supervisor.wait_one(supervisor.launch("dependency_install", command, dict(os.environ)),
                        min(180, max(0.0, admission_end - time.monotonic())))
    sys.path.insert(0, str(deps))
    importlib.invalidate_caches()
    actual = importlib.util.find_spec("torch")
    if actual is None or actual.origin != base["torch_origin"]:
        raise RuntimeError("dependency overlay changed Torch origin")
    import torch
    devices = gpu_devices(os.environ, torch.cuda.device_count())
    write_json(supervisor.root / "gpu_visibility.json", {
        "actual_gpu_count": torch.cuda.device_count(), "devices": devices,
        "torch_version": torch.__version__, "cuda": torch.version.cuda})
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(deps), str(root / "src"))),
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.model == "12b":
        staged = deps / args.checkpoint.name
        stage_command = [sys.executable, str(root / "stage_checkpoint.py"), str(args.checkpoint),
                         str(staged), str(args.deadline_unix - 5)]
        supervisor.wait_one(supervisor.launch("stage_checkpoint", stage_command, env), 1440)
        args.checkpoint = staged
        admission_end = time.monotonic() + 3600
    admission_dir = admission_root(args)
    if node == 0:
        command = worker_command(root, args, mode="admission", index=0, output_dir=admission_dir)
        admission_remaining = admission_end - time.monotonic()
        if admission_remaining <= 0:
            raise TimeoutError("installation consumed the long-shape admission budget")
        supervisor.wait_one(supervisor.launch("admission", command,
            worker_environment(env, devices[0], args.allocated_gpus, node)), admission_remaining)
    barrier_deadline = min(args.deadline_unix, time.time() + 120) if node == 0 else args.deadline_unix
    wait_for_admission(admission_dir / "admission.json", admission_dir.parent / "status.json",
                       barrier_deadline)
    write_json(supervisor.root / "admission_barrier.json", {
        "status": "SHARED_ADMISSION_OBSERVED", "source": str(admission_dir / "admission.json"),
        "node_index": node, "observed_unix": time.time()})
    workers = []
    for local_index, device in enumerate(devices):
        index = node * 8 + local_index
        command = worker_command(root, args, mode="full", index=index,
                                 output_dir=supervisor.root / "workers" / str(index))
        workers.append(supervisor.launch(f"worker_{index}", command,
            worker_environment(env, device, args.allocated_gpus, node)))
    supervisor.wait_all(workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["e4b", "12b"], required=True)
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--allocated-gpus", type=int, choices=[8, 16], default=16)
    parser.add_argument("--prior-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    ranks = platform_ranks(os.environ)
    node, leader = node_binding(os.environ, args.allocated_gpus)
    if not leader:
        print("Gate C supervisor runs only on each node's local rank zero", ranks)
        return 0
    node_root = args.attempt_dir / f"node-{node}" if args.allocated_gpus == 16 else args.attempt_dir
    node_root.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    started = time.monotonic()
    supervisor = Supervisor(node_root, args.deadline_unix)
    write_json(node_root / "launch.json", {
        "model": args.model, "attention_backend": "eager",
        "checkpoint": str(args.checkpoint),
        "deadline_unix": args.deadline_unix, "ranks": ranks,
        "requested_gpu_count": args.allocated_gpus, "node_gpu_count": 8,
        "node_index": node, "hostname": os.uname().nodename,
        "workers_after_admission": args.allocated_gpus,
        "worker_indices": list(range(node * 8, (node + 1) * 8)),
        "platform_environment": {key: os.environ.get(key) for key in
            ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")},
        "batch_size": 1, "same_gpu_packing": 1,
        "platform_allocation_bound": False, "prior_roots": [str(p) for p in args.prior_root]})
    def interrupted(signum, frame):
        raise InterruptedError(f"received signal {signum}")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    status = {"status": "FAILED", "exit_code": 1}
    try:
        if remaining_timeout(args.deadline_unix, time.time()) <= 0:
            raise TimeoutError("entry deadline already expired; no installation/model work")
        run(args, root, supervisor, node)
        status.update(status="WORKERS_COMPLETE", exit_code=0)
    except BaseException as error:
        status.update(error_type=type(error).__name__, error=str(error),
                      exit_code=124 if isinstance(error, TimeoutError) else 1)
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        status.update(children=supervisor.close(), elapsed_seconds=time.monotonic() - started,
                      platform_release_verified=False, result_validation="executor_readback_required")
        status["node_index"] = node
        write_json(node_root / "status.json", status)
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
