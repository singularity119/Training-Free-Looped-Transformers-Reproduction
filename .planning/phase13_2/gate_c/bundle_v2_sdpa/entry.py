#!/usr/bin/env python3
"""Gate C eight-GPU supervisor, packaged at bundle root as entry.py.

One GPU first establishes long-shape admission. Only then are eight independent
batch-one workers launched. The absolute deadline bounds this process tree, not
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


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def platform_ranks(environment):
    return {name: int(environment[name]) for name in
            ("RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK") if name in environment}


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
    command = [sys.executable, str(root / "scripts/loopscope/phase13_2/acquisition.py"),
        "--checkpoint", str(args.checkpoint),
        "--calibration", str(root / "inputs/calibration.jsonl"),
        "--output-dir", str(output_dir), "--kernel-policy", args.kernel_policy,
        "--attention-backend", args.attention_backend,
        "--worker-index", str(index), "--worker-count", "8", "--mode", mode]
    prior_roots = list(args.prior_root)
    if mode == "full":
        prior_roots.append(args.attempt_dir / "admission")
    for prior in prior_roots:
        command.extend(["--prior-root", str(prior)])
    return command


def worker_environment(base, device):
    return dict(base, CUDA_VISIBLE_DEVICES=device,
                P132_PLATFORM_CUDA_VISIBLE_DEVICES=base.get("CUDA_VISIBLE_DEVICES", "unset"),
                P132_ALLOCATED_GPUS="8")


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


def run(args, root, supervisor):
    admission_end = time.monotonic() + 1770
    folder = root / "scripts/loopscope/phase13_2"
    spec = importlib.util.spec_from_file_location("p132_bootstrap", folder / "bootstrap_env.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    torch_spec = importlib.util.find_spec("torch")
    base = {"python": sys.version, "torch_version": importlib.metadata.version("torch"),
            "torch_origin": None if torch_spec is None else torch_spec.origin,
            "installation_scope": "fresh /tmp overlay; vendor Torch/CUDA unchanged"}
    write_json(args.attempt_dir / "base_environment.json", base)
    if sys.version_info < (3, 11) or base["torch_version"].split("+")[0] != "2.10.0":
        raise RuntimeError("requires image Python>=3.11 and original Torch2.10.0")
    deps = bootstrap.create_local_dependencies()
    command = bootstrap.pip_command(sys.executable, deps, folder / "requirements_gpu.txt")
    write_json(args.attempt_dir / "dependency_install.json", {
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
    write_json(args.attempt_dir / "gpu_visibility.json", {
        "actual_gpu_count": torch.cuda.device_count(), "devices": devices,
        "torch_version": torch.__version__, "cuda": torch.version.cuda})
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(deps), str(root / "src"))),
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    admission_dir = args.attempt_dir / "admission"
    command = worker_command(root, args, mode="admission", index=0, output_dir=admission_dir)
    admission_remaining = admission_end - time.monotonic()
    if admission_remaining <= 0:
        raise TimeoutError("installation consumed the long-shape admission budget")
    supervisor.wait_one(supervisor.launch("admission", command,
        worker_environment(env, devices[0])), admission_remaining)
    admission = json.loads((admission_dir / "admission.json").read_text())
    if admission.get("status") != "ADMISSION_COMPLETE":
        raise RuntimeError("worker did not close long-shape admission")
    workers = []
    for index, device in enumerate(devices):
        command = worker_command(root, args, mode="full", index=index,
                                 output_dir=args.attempt_dir / "workers" / str(index))
        workers.append(supervisor.launch(f"worker_{index}", command, worker_environment(env, device)))
    supervisor.wait_all(workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--kernel-policy", choices=["native", "fused"], required=True)
    parser.add_argument("--attention-backend", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--prior-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    ranks = platform_ranks(os.environ)
    if any(rank > 0 for rank in ranks.values()):
        print("Gate C supervisor runs only on platform rank zero", ranks)
        return 0
    args.attempt_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    started = time.monotonic()
    supervisor = Supervisor(args.attempt_dir, args.deadline_unix)
    write_json(args.attempt_dir / "launch.json", {
        "kernel_policy": args.kernel_policy, "attention_backend": args.attention_backend,
        "checkpoint": str(args.checkpoint),
        "deadline_unix": args.deadline_unix, "ranks": ranks,
        "requested_gpu_count": 8, "workers_after_admission": 8,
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
        run(args, root, supervisor)
        status.update(status="WORKERS_COMPLETE", exit_code=0)
    except BaseException as error:
        status.update(error_type=type(error).__name__, error=str(error),
                      exit_code=124 if isinstance(error, TimeoutError) else 1)
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        status.update(children=supervisor.close(), elapsed_seconds=time.monotonic() - started,
                      platform_release_verified=False, result_validation="executor_readback_required")
        write_json(args.attempt_dir / "status.json", status)
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
