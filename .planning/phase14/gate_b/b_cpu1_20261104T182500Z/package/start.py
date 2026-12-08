#!/usr/bin/env python3
"""Lingjing-only bounded CPU format sidecar, reusing accepted A read-only input."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    package = config_path.parent
    evidence = package / "bootstrap"
    evidence.mkdir(exist_ok=False)
    started = time.monotonic()
    try:
        source = package / "code/scripts/loopscope/phase14_data_start.py"
        spec = importlib.util.spec_from_file_location("accepted_cpu_resources", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        write(evidence / "resources.json", module.resources({"cpu_limit": 32, "memory_limit_gib": 128, "workers": 24}))
        dependencies = "/tmp/phase14_format_deps_" + config["run_id"]
        result = subprocess.run([sys.executable, "-m", "pip", "install", "--target", dependencies,
            "numpy==2.0.2", "pyarrow==19.0.1", "transformers==4.57.1", "tokenizers==0.22.1", "jinja2==3.1.6"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        if result.returncode:
            raise RuntimeError("FORMAT_DEPENDENCY_INSTALL_FAILED")
        env = os.environ.copy()
        env["PYTHONPATH"] = dependencies + ":" + str(package / "code/src")
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["OMP_NUM_THREADS"] = "1"
        command = [sys.executable, str(package / "code/scripts/loopscope/phase14_format.py"),
                   "--data-root", config["data_root"], "--output", str(package / "format"), "--workers", "24"]
        write(evidence / "command.json", {"command": command, "timeout_seconds": 7200})
        result = subprocess.run(command, env=env, timeout=7200)
        if result.returncode:
            raise RuntimeError("FORMAT_CHILD_FAILED")
        write(evidence / "complete.json", {"exit_code": 0, "elapsed_seconds": time.monotonic() - started})
    except Exception as exc:
        write(evidence / "failure.json", {"error_type": type(exc).__name__,
            "code": str(exc) if isinstance(exc, RuntimeError) else "FORMAT_BOOTSTRAP_FAILED",
            "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
