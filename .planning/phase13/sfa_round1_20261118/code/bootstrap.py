#!/usr/bin/env python3
"""Lingjing node-leader launcher for the frozen SFA worker."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_config(config):
    mode, cards, packing = config["mode"], config["cards"], config["packing"]
    if (mode, cards) not in (("smoke", 1), ("formal", 16)) or type(cards) is not int:
        raise ValueError("expected one-card smoke or sixteen-card formal allocation")
    if type(packing) is not int or packing < 1:
        raise ValueError("packing must be a positive number of workers per GPU")
    root = Path(config["root"])
    if not root.is_absolute() or Path(config.get("output", root / "output")) != root / "output":
        raise ValueError("expected an absolute package root and its own output directory")
    wall = config.get("wall_seconds", 1700 if mode == "smoke" else 7 * 24 * 3600)
    if type(wall) is not int or wall <= 0 or (mode == "smoke" and wall >= 1800):
        raise ValueError("expected positive wall_seconds and smoke below 30 minutes")
    return root, wall


RANK_KEYS = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")


def node_binding(cards, env):
    per_node = 1 if cards == 1 else 8
    if cards == 1 and all(k not in env for k in RANK_KEYS):
        return 0, True, per_node
    rank, local, world, local_world = (int(env[k]) for k in RANK_KEYS)
    if world != cards or local_world != per_node or not 0 <= rank < cards or local != rank % per_node:
        raise ValueError(f"unexpected Lingjing rank assignment {(rank, local, world, local_world)}")
    return rank // per_node, local == 0, per_node


def visible_devices(mask, physical, per_node):
    if mask is None:
        # UUIDs also work when a container maps physical devices to new ordinals.
        devices = [line.split(",", 1)[0].strip() for line in physical.splitlines() if line.strip()]
    else:
        devices = [s.strip() for s in mask.split(",")]
    if len(devices) != per_node or len(set(devices)) != per_node or any(d in ("", "-1") for d in devices):
        raise ValueError(f"expected {per_node} visible GPUs, got {devices}")
    return devices


def worker_plan(node, devices, cards, packing):
    first = node * len(devices) * packing
    return [dict(rank=first + i, world=cards * packing, device=devices[i // packing])
            for i in range(len(devices) * packing)]


def stop_processes(children):
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    grace = time.monotonic() + 10
    for child in children:
        try:
            child.wait(timeout=max(0, grace - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def start_logged(command, env, logfile):
    with logfile.open("x", encoding="utf-8") as stream:
        return subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)


def run_leader(config, root, wall, node, per_node):
    started = time.monotonic()
    deadline = started + wall
    output = root / "output"
    if node == 0:
        output.mkdir(exist_ok=True)
    else:
        parent_deadline = min(deadline, started + 120)
        while not output.is_dir():
            if time.monotonic() >= parent_deadline:
                raise TimeoutError(f"shared output parent unavailable: {output}")
            time.sleep(0.5)
    evidence = output / f"node-{node}"
    evidence.mkdir()
    tmp = Path(tempfile.mkdtemp(prefix="phase13-sfa-"))
    source, venv = tmp / "runtime", tmp / "venv"
    env = dict(os.environ, PYTHONPATH=str(source / "src"), PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONUNBUFFERED="1")
    children = {}
    phase = "startup"
    try:
        write_json(evidence / "startup.json", dict(node=node, mode=config["mode"], cards=config["cards"],
                   packing=config["packing"], wall_seconds=wall, root=str(root), local_runtime=str(source),
                   python=sys.version, executable=sys.executable, hostname=platform.node(),
                   platform=platform.platform(), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   launcher_environment={k: os.environ.get(k) for k in (*RANK_KEYS, "CUDA_VISIBLE_DEVICES")}))
        phase = "gpu_inventory"
        query = subprocess.run(["nvidia-smi", "--query-gpu=uuid,index,name,memory.total,driver_version",
                                "--format=csv,noheader"], capture_output=True, text=True,
                               timeout=min(30, wall))
        write_json(evidence / "allocated_devices.json", dict(exit_code=query.returncode,
                   devices=query.stdout, stderr=query.stderr))
        query.check_returncode()
        devices = visible_devices(env.get("CUDA_VISIBLE_DEVICES"), query.stdout, per_node)
        plan = worker_plan(node, devices, config["cards"], config["packing"])
        write_json(evidence / "worker_plan.json", plan)
        phase = "stage_runtime"
        shutil.copytree(root / "runtime", source, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        worker = source / "scripts/loopscope/sfa_worker.py"
        if not worker.is_file():
            raise FileNotFoundError(worker)
        phase = "setup"
        setup = ["bash", str(root / "setup_cu121.sh"), sys.executable, str(venv)]
        children["setup"] = start_logged(setup, env, evidence / "setup.log")
        code = children["setup"].wait(timeout=max(0, deadline - time.monotonic()))
        if code:
            raise subprocess.CalledProcessError(code, setup)
        for name in ("environment.json", "installed_requirements.txt"):
            shutil.copyfile(venv / name, evidence / name)
        phase = "workers"
        for key in RANK_KEYS:
            env.pop(key, None)
        for item in plan:
            rank = item["rank"]
            args = [str(venv / "bin/python"), str(worker), "--root", str(root),
                    "--rank", str(rank), "--world", str(item["world"])]
            child_env = dict(env, CUDA_VISIBLE_DEVICES=item["device"])
            children[rank] = start_logged(args, child_env, evidence / f"worker-{rank}.log")
        pending = {item["rank"] for item in plan}
        while pending:
            for rank in sorted(pending):
                code = children[rank].poll()
                if code is None:
                    continue
                write_json(evidence / f"worker-{rank}-exit.json", dict(rank=rank, exit_code=code))
                if code:
                    raise RuntimeError(f"worker {rank} exited {code}")
                pending.remove(rank)
            if pending:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"worker deadline expired: {sorted(pending)}")
                time.sleep(1)
        write_json(evidence / "complete.json", dict(status="NODE_WORKERS_EXITED_ZERO",
                   workers=len(plan), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        stop_processes(children.values())
        write_json(evidence / "failure.json", dict(phase=phase, exception=type(exc).__name__,
                   reason=str(exc), traceback=traceback.format_exc(),
                   child_exit_codes={str(k): p.returncode for k, p in children.items()},
                   elapsed_seconds=time.monotonic() - started))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    root, wall = validate_config(config)
    if not args.execute:
        print(json.dumps(dict(status="INSPECT_ONLY", config=config)))
        return
    node, leader, per_node = node_binding(config["cards"], os.environ)
    if not leader:
        print(json.dumps(dict(status="NON_COORDINATOR_EXIT", node=node)), flush=True)
        return

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")

    signal.signal(signal.SIGTERM, interrupt)
    run_leader(config, root, wall, node, per_node)


if __name__ == "__main__":
    main()
