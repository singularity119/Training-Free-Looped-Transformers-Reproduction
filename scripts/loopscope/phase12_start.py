#!/usr/bin/env python3
"""Lingjing single-H20 synthetic smoke entry; never launches formal inputs."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time


def run_step(command, deadline, **kwargs):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Phase12 synthetic smoke total deadline exhausted")
    child = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        code = child.wait(timeout=remaining)
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=1740)
    args = parser.parse_args()
    if not 0 < args.timeout_seconds < 1800:
        raise ValueError("smoke must remain below30 minutes")
    root = args.root
    started = time.monotonic()
    deadline = started + args.timeout_seconds
    log = root / "bootstrap"
    log.mkdir(exist_ok=False)
    try:
        allocation = {k: os.environ.get(k) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")}
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("Gate B only permits one card")
        (log / "allocation.json").write_text(json.dumps(allocation, indent=2))
        work = Path(tempfile.mkdtemp(prefix="phase12-smoke-"))
        with tarfile.open(root / "runtime.tar.gz") as archive:
            archive.extractall(work, filter="data")
        info = json.loads((work / "bundle-info.json").read_text())
        config = json.loads((root / "experiment.json").read_text())
        if config["source_commit"] != info["source_commit"] or config["synthetic"] is not True:
            raise ValueError("smoke source/scope differs")
        protected = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                     if d.metadata["Name"].lower().replace("_", "-").startswith(("torch", "triton", "nvidia", "cuda", "flash"))}
        constraints = work / "accelerator-constraints.txt"
        constraints.write_text("".join(f"{key}=={value}\n" for key, value in sorted(protected.items())))
        env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        with (log / "install.log").open("x") as handle:
            run_step([sys.executable, "-m", "pip", "install", "transformers==4.51.3", "jinja2==3.1.6", "--constraint", str(constraints)],
                     deadline, stdout=handle, stderr=subprocess.STDOUT, env=env)
        if any(importlib.metadata.version(name) != version for name, version in protected.items()):
            raise RuntimeError("image accelerator dependency changed")
        scripts = work / "scripts/loopscope"
        # The pool is constructed from artificial strings in committed source.
        # No inference/scoring benchmark prefix is accessed by this entry.
        prepare = """import json,sys
from pathlib import Path
from tflt.loopscope.phase12_pipeline import synthetic_inputs,BENCHMARKS
root=Path(sys.argv[1]);root.mkdir()
rows=synthetic_inputs(long=True)
for bench in BENCHMARKS:
 with (root/(bench+'.jsonl')).open('x') as h:
  for row in rows:
   if row['benchmark']==bench:h.write(json.dumps(row)+'\\n')
"""
        run_step([sys.executable, "-c", prepare, str(root / "synthetic_inputs")], deadline, env=env)
        command = [sys.executable, str(scripts / "phase12_launch.py"), "--inference-dir", str(root / "synthetic_inputs"),
                   "--model-dir", config["model_mount"], "--output-dir", str(root / "runs"),
                   "--total-gpus", "1", "--synthetic", "--synthetic-max-new-tokens", "256",
                   "--timeout-seconds", str(max(1, int(deadline-time.monotonic())))]
        with (log / "worker.log").open("x") as handle:
            run_step(command, deadline, env=env, stdout=handle, stderr=subprocess.STDOUT)
        run_step([sys.executable, str(scripts / "phase12_pipeline.py"), "seal", "--inference-dir", str(root / "synthetic_inputs"),
                  "--records", str(root / "runs/worker-00/records.jsonl"), "--output", str(root / "sealed"), "--synthetic"],
                 deadline, env=env, stdout=subprocess.DEVNULL)
        summary = {"status": "SYNTHETIC_SMOKE_COMPLETE", "source_commit": info["source_commit"],
                   "elapsed_seconds": time.monotonic() - started, "target_gold_loaded": False,
                   "formal_model_forward_performed": False, "cards": 1, "batch": 1, "packing": 1,
                   "synthetic_max_new_tokens": 256, "formal_max_new_tokens": 8192,
                   "long_8192_capacity": "NOT_ESTABLISHED", "command": command,
                   "phase_seal": str(root / "sealed/phase_seal.json")}
        (root / "smoke_complete.json").write_text(json.dumps(summary, indent=2))
    except BaseException as exc:
        (log / "failure.json").write_text(json.dumps({"status": "FAILED", "exception_type": type(exc).__name__,
             "reason": str(exc), "elapsed_seconds": time.monotonic()-started, "target_gold_loaded": False}, indent=2))
        raise


if __name__ == "__main__":
    main()
