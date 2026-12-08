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
    put(path, value)


def validate_config(config):
    mode, cards, packing = config["mode"], config["cards"], config["packing"]
    if (mode, cards) not in (("smoke", 1), ("formal", 8)) or type(cards) is not int:
        raise ValueError("expected one-card smoke or eight-card formal allocation")
    if type(packing) is not int or packing < 1:
        raise ValueError("packing must be a positive number of workers per GPU")
    root = Path(config["root"])
    if not root.is_absolute() or Path(config.get("output", root / "output")) != root / "output":
        raise ValueError("expected an absolute package root and its own output directory")
    return root, None


RANK_KEYS = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")


def node_binding(cards, env):
    per_node = 1 if cards == 1 else 8
    if cards in (1, 8) and all(k not in env for k in RANK_KEYS):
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

    output = root / "output"
    from uuid import uuid4
    evidence = output / "attempts" / f"node-{node}-{uuid4().hex}"
    evidence.mkdir(parents=True)
    tmp = Path(tempfile.mkdtemp(prefix="phase13-sfa-"))
    source, deps = tmp / "runtime", tmp / "qwen3_deps"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(source / "src"), os.getenv("PYTHONPATH")))),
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
                               timeout=30)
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
        setup = [sys.executable, "-m", "pip", "install", "--isolated", "--target", str(deps),
                 "--no-deps", "--only-binary=:all:", "--index-url", "https://mirrors.aliyun.com/pypi/simple/",
                 "transformers==4.51.3", "tokenizers==0.21.1", "huggingface-hub==0.30.2",
                 "safetensors==0.5.3", "jinja2==3.1.6"]
        children["setup"] = start_logged(setup, env, tmp / "setup.log")
        code = children["setup"].wait()
        publish_local(tmp / "setup.log", evidence / "setup.log")
        if code:
            raise subprocess.CalledProcessError(code, setup)
        env["PYTHONPATH"] = str(deps) + os.pathsep + env["PYTHONPATH"]
        phase = "workers"
        for key in RANK_KEYS:
            env.pop(key, None)
        for item in plan:
            rank = item["rank"]
            args = [sys.executable, str(worker), "--root", str(root),
                    "--rank", str(rank), "--world", str(item["world"])]
            child_env = dict(env, CUDA_VISIBLE_DEVICES=item["device"], Q39_DIAGNOSTICS=str(evidence))
            children[rank] = start_logged(args, child_env, tmp / f"worker-{rank}.log")
        pending = {item["rank"] for item in plan}
        while pending:
            for rank in sorted(pending):
                code = children[rank].poll()
                if code is None:
                    continue
                publish_local(tmp / f"worker-{rank}.log", evidence / f"worker-{rank}.log")
                write_json(evidence / f"worker-{rank}-exit.json", dict(rank=rank, exit_code=code))
                if code:
                    raise RuntimeError(f"worker {rank} exited {code}")
                pending.remove(rank)
            if pending:
                time.sleep(1)
        write_json(evidence / "complete.json", dict(status="NODE_WORKERS_EXITED_ZERO",
                   workers=len(plan), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        stop_processes(children.values())
        for log in tmp.glob("*.log"):
            publish_local(log, evidence / log.name)
        write_json(evidence / "failure.json", dict(phase=phase, exception=type(exc).__name__,
                   reason=str(exc), traceback=traceback.format_exc(),
                   child_exit_codes={str(k): p.returncode for k, p in children.items()},
                   elapsed_seconds=time.monotonic() - started))
        raise


def main():
    global put, publish_local
    sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime/scripts/loopscope"))
    from resume_io import put, publish_local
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
