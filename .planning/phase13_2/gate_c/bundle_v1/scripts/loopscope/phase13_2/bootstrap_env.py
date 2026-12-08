#!/usr/bin/env python3
"""Attempt-local dependency overlay, inside the outer preflight deadline."""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def pip_command(python, target, requirements):
    # Explicit closure + no-deps means pip cannot choose a Torch/CUDA dependency.
    return [python, "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
            "--no-deps", "--no-compile", "--only-binary=:all:", "--target", str(target),
            "--index-url", "https://mirrors.aliyun.com/pypi/simple/",
            "--timeout", "15", "--retries", "0", "-r", str(requirements)]


def create_local_dependencies():
    # pip --target moves thousands of small files after reporting installation
    # success. Keep that operation off the Jindo/OSS evidence mount.
    return Path(tempfile.mkdtemp(prefix="p132b_deps_", dir="/tmp"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--representatives", required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--kernel-policy", choices=["native", "fused"], default="native")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    folder = Path(__file__).resolve().parent
    torch_spec = importlib.util.find_spec("torch")
    base = {"python": sys.version, "torch_version": importlib.metadata.version("torch"),
            "torch_origin": None if torch_spec is None else torch_spec.origin,
            "installation_scope": "fresh container-local /tmp deps target; no vendor uninstall/upgrade"}
    with (args.attempt_dir / "base_environment.json").open("x") as handle:
        json.dump(base, handle, indent=2)
    if sys.version_info < (3, 11) or base["torch_version"].split("+")[0] != "2.10.0":
        raise RuntimeError("requires image Python>=3.11 and original Torch2.10.0 before install")
    deps = create_local_dependencies()
    requirements = folder / "requirements_gpu.txt"
    command = pip_command(sys.executable, deps, requirements)
    with (args.attempt_dir / "dependency_install.json").open("x") as handle:
        json.dump({"command": command, "timeout_seconds": 180,
                   "included_in_outer_deadline": True,
                   "local_dependency_dir": str(deps),
                   "dependency_files_persisted_to_oss": False}, handle, indent=2)
    # pip output is already captured by the outer launcher. No credentials or
    # user pip config are passed, and native extensions cannot compile here.
    subprocess.run(command, check=True, timeout=180)
    sys.path.insert(0, str(deps))
    importlib.invalidate_caches()
    actual = importlib.util.find_spec("torch")
    if actual is None or actual.origin != base["torch_origin"]:
        raise RuntimeError("dependency overlay changed Torch import origin")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(deps), str(root / "src"))))
    command = [sys.executable, str(folder / "preflight.py"),
        "--checkpoint", args.checkpoint, "--representatives", args.representatives,
        "--output-dir", str(args.attempt_dir / "evidence")]
    command.extend(["--kernel-policy", args.kernel_policy])
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
