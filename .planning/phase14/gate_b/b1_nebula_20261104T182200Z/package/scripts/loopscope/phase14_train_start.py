#!/usr/bin/env python3
"""Nebula Gate B bootstrap: fixed snapshot, bounded child, aggregate receipts."""
import argparse
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO_ID = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
PREFIX = "deltalake/other_sample/users/557030/tflt/phase14"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def download_file(item, destination, evidence_root):
    """Use fixed-revision URLs; retain only endpoint/filename/bytes, never redirects."""
    filename = item["name"]
    target = destination / filename
    failures = []
    for endpoint in ("https://huggingface.co", "https://hf-mirror.com"):
        url = endpoint + "/" + REPO_ID + "/resolve/" + REVISION + "/" + filename
        partial = target.with_suffix(target.suffix + ".partial")
        started = time.monotonic()
        child = subprocess.Popen(["curl", "--fail", "--location", "--silent",
            "--connect-timeout", "30", "--max-time", "1800", "--speed-time", "120",
            "--speed-limit", "1024", "--output", str(partial), url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while child.poll() is None:
            write(evidence_root / (filename + ".progress.json"), {
                "filename": filename, "endpoint": endpoint, "phase": "download",
                "observed_unix": time.time(), "bytes": partial.stat().st_size if partial.exists() else 0,
                "elapsed_seconds": time.monotonic() - started})
            time.sleep(5)
        size = partial.stat().st_size if partial.exists() else 0
        if child.returncode == 0 and size > 0 and (item.get("size") is None or size == item["size"]):
            partial.replace(target)
            return {"filename": filename, "endpoint": endpoint, "bytes": size,
                    "revision": REVISION, "prior_failures": failures}
        failures.append({"endpoint": endpoint, "exit_code": child.returncode, "bytes": size})
    raise RuntimeError("FIXED_REVISION_DOWNLOAD_FAILED:" + filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    mount = Path(config.get("oss_mount", "/data/oss_bucket_0"))
    if not (mount / PREFIX / "data/a5_jinja_20261104T165600Z/summary.json").is_file():
        raise RuntimeError("ACCEPTED_A_MOUNT_NOT_VISIBLE")
    root = mount / PREFIX / "gate_b" / config["run_id"]
    boot = root / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write(boot / "started.json", {"run_id": config["run_id"], "pid": os.getpid(),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_mount": str(mount), "platform": "NEBULA", "description": config["description"]})
    try:
        import torch
        import transformers
        write(boot / "runtime.json", {"python": sys.version, "torch": torch.__version__,
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "gpu_count": torch.cuda.device_count(), "gpus": [
                {"name": torch.cuda.get_device_name(i), "total_memory": torch.cuda.get_device_properties(i).total_memory}
                for i in range(torch.cuda.device_count())]})
        if not torch.cuda.is_available() or torch.cuda.device_count() != config["gpus_per_worker"]:
            raise RuntimeError("GPU_ALLOCATION_MISMATCH")
        metadata = json.loads((config_path.parent / "model_source.json").read_text())
        if metadata["repo"] != REPO_ID or metadata["revision"] != REVISION:
            raise RuntimeError("MODEL_SOURCE_IDENTITY_MISMATCH")
        model_root = mount / PREFIX / "models/Qwen3-4B-Instruct-2507" / REVISION
        source_receipt = model_root / "phase14_source.json"
        if source_receipt.exists():
            receipt = json.loads(source_receipt.read_text())
            if receipt["repo"] != REPO_ID or receipt["revision"] != REVISION:
                raise RuntimeError("EXISTING_MODEL_IDENTITY_MISMATCH")
            for file in receipt["files"]:
                if (model_root / file["filename"]).stat().st_size != file["bytes"]:
                    raise RuntimeError("EXISTING_MODEL_SIZE_MISMATCH")
            write(boot / "model_source.json", {**receipt, "reused": True})
        else:
            scratch = Path("/tmp") / ("phase14_model_" + config["run_id"])
            scratch.mkdir(parents=True, exist_ok=False)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                files = list(pool.map(lambda item: download_file(item, scratch, boot / "downloads"), metadata["files"]))
            model_root.mkdir(parents=True, exist_ok=True)
            for item in files:
                target = model_root / item["filename"]
                if target.exists():
                    raise RuntimeError("UNACCEPTED_EXISTING_MODEL_FILE")
                shutil.copyfile(scratch / item["filename"], target)
                if target.stat().st_size != item["bytes"]:
                    raise RuntimeError("MODEL_PUBLICATION_SIZE_MISMATCH")
            receipt = {"repo": REPO_ID, "revision": REVISION, "metadata_endpoint": metadata["metadata_endpoint"],
                "files": files, "created_by_run": config["run_id"]}
            write(source_receipt, receipt)
            write(boot / "model_source.json", {**receipt, "reused": False})
        package = config_path.parent
        env = os.environ.copy()
        env["PYTHONPATH"] = str(package / "src")
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["HF_HUB_OFFLINE"] = "1"
        env["OMP_NUM_THREADS"] = "8"
        command = [sys.executable, str(package / "scripts/loopscope/phase14_preflight.py"),
                   "--model-path", str(model_root), "--output", str(root / "preflight")]
        if config.get("scopes"):
            command += ["--scopes"] + config["scopes"]
        write(boot / "command.json", {"command": command, "timeout_seconds": config.get("compute_timeout_seconds", 1800)})
        result = subprocess.run(command, env=env, timeout=config.get("compute_timeout_seconds", 1800))
        if result.returncode:
            raise RuntimeError("PREFLIGHT_CHILD_FAILED")
        write(boot / "complete.json", {"exit_code": 0, "elapsed_seconds": time.monotonic() - started})
    except Exception as exc:
        write(boot / "failure.json", {"error_type": type(exc).__name__,
            "code": str(exc) if isinstance(exc, RuntimeError) else "BOOTSTRAP_EXCEPTION",
            "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
