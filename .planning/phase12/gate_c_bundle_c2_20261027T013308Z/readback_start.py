#!/usr/bin/env python3
"""A10016 packed missing-only continuation; preserve all prior successful generations."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def run_step(command, deadline, **kwargs):
    child = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        code = child.wait(timeout=max(1, deadline-time.monotonic()))
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        raise


def wait_file(path, root, deadline):
    while not path.exists():
        failures = [p for p in [*(root / "bootstrap").glob("node-*/failure.json"),
                               *(root / "runs").glob("node-*/failure.json")] if p.exists()]
        if failures:
            raise RuntimeError("peer failed: " + str(failures[0]))
        if time.monotonic() >= deadline:
            raise TimeoutError("formal deadline waiting for " + str(path))
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != 16 or local != rank % 8 or not 0 <= rank < 16:
        raise ValueError("formal requires 16 ranks in two eight-card nodes")
    if local:
        return
    node = rank // 8
    root = args.root
    log = root / "bootstrap" / ("node-%02d" % node)
    log.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        config = json.loads((root / "experiment.json").read_text())
        if (config["synthetic"] is not False or config["formal"]["total_cards"] != 16 or
                config["formal"]["quota_project"] != "a100_agi_large_16" or
                config["formal"]["gpu_type"] != "A100-8x-640G" or config["max_new_tokens"] != 8192):
            raise ValueError("frozen formal resource/generation boundary differs")
        deadline = started + config["formal"]["timeout_seconds"]
        write_json(log / "allocation.json", {"node": node, "hostname": os.uname().nodename,
            "environment": {key: os.environ.get(key) for key in
            ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target_gold_loaded": False})
        work = Path(tempfile.mkdtemp(prefix="phase12-formal-"))
        with tarfile.open(root / "runtime.tar.gz") as archive:
            archive.extractall(work, filter="data")
        info = json.loads((work / "bundle-info.json").read_text())
        if config["source_commit"] != info["source_commit"]:
            raise ValueError("runtime source differs from formal config")
        protected = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                     if d.metadata["Name"].lower().replace("_", "-").startswith(
                         ("torch", "triton", "nvidia", "cuda", "flash"))}
        constraints = work / "accelerator-constraints.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in sorted(protected.items())))
        env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        with (log / "install.log").open("x") as handle:
            run_step([sys.executable, "-m", "pip", "install", "transformers==4.51.3", "jinja2==3.1.6",
                "--constraint", str(constraints)], deadline, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if any(importlib.metadata.version(name) != version for name, version in protected.items()):
            raise RuntimeError("image accelerator dependency changed")
        model = Path(config["model_mount"])
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
            if not (model / name).is_file():
                raise FileNotFoundError(model / name)
        index = model / "model.safetensors.index.json"
        weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        for name in weights:
            if not (model / name).is_file() or (model / name).stat().st_size == 0:
                raise FileNotFoundError(model / name)
        inference = work / "inference"
        inference.mkdir()
        for bench in ("logiqa2", "math500", "bbh"):
            shutil.copyfile(Path(config["inference_mount"]) / (bench + ".jsonl"), inference / (bench + ".jsonl"))
        write_json(log / "ready.json", {"source_commit": info["source_commit"], "model_mount": str(model),
            "model_revision": "UNVERIFIED_OSS_COPY", "model_weight_files": sorted(weights),
            "inference_mount": config["inference_mount"], "inference_files": [b + ".jsonl" for b in ("logiqa2", "math500", "bbh")],
            "target_gold_loaded": False, "protected_accelerator_versions": protected})
        scripts = work / "scripts/loopscope"
        if node == 0:
            run_step([sys.executable, str(scripts / "phase12_resume.py"), "prepare",
                "--inference-dir", str(inference), "--prior-root", config["resume"]["prior_root"],
                "--current-root", str(root), "--expected-success", str(config["resume"]["successful_count"])],
                deadline, env=env)
        else:
            wait_file(root / "recovery/ready.json", root, deadline)
        command = [sys.executable, str(scripts / "phase12_packed_launch.py"), "--inference-dir", str(inference),
            "--model-dir", str(model), "--output-dir", str(root / "runs"), "--total-gpus", "16",
            "--gpu-family", "A100", "--source-commit", info["source_commit"],
            "--packing", str(config["packing"]), "--selection-file", str(root / "recovery/missing.json"),
            "--timeout-seconds", str(max(1, int(deadline-time.monotonic())))]
        # Workers inherit platform stdout, and each record/progress snapshot is closed.
        run_step(command, deadline, env=env)
        for peer in range(2):
            wait_file(root / "runs" / ("node-%02d" % peer) / "complete.json", root, deadline)
        if node == 0:
            run_step([sys.executable, str(scripts / "phase12_resume.py"), "close",
                "--inference-dir", str(inference), "--prior-root", config["resume"]["prior_root"],
                "--current-root", str(root)], deadline, env=env)
            write_json(root / "formal_complete.json", {"status": "RAW_AND_BLIND_EXTRACTION_SEALED",
                "source_commit": info["source_commit"], "records": 42915, "target_gold_loaded": False,
                "max_new_tokens": 8192, "cards": 16, "batch": 1, "packing": config["packing"],
                "prior_successful_records": config["resume"]["successful_count"],
                "new_records": config["resume"]["missing_count"],
                "elapsed_seconds": time.monotonic()-started, "phase_seal": str(root / "sealed/phase_seal.json")})
        else:
            wait_file(root / "formal_complete.json", root, deadline)
    except BaseException as exc:
        write_json(log / "failure.json", {"status": "FORMAL_ATTEMPT_FAILED", "exception_type": type(exc).__name__,
            "reason": str(exc), "elapsed_seconds": time.monotonic()-started, "target_gold_loaded": False})
        raise


if __name__ == "__main__":
    main()
