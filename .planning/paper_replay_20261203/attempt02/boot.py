"""Lingjing entry for the five archived-token replay paths on one A100."""
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/jindofs_temp/users/557030/tflt/pr261203r2")
CHECKPOINT = Path("/jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B")


def main():
    if any(int(os.environ.get(k, "1")) != 1 for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        raise RuntimeError("The replay requires one process on one GPU")
    output = ROOT / "output"
    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    launch = output / "launches" / timestamp
    launch.mkdir(parents=True)
    with (launch / "container.json").open("w") as f:
        json.dump(dict(python=platform.python_version(), torch=importlib.metadata.version("torch"),
                       host=platform.node(), entry=str(Path(__file__)), checkpoint=str(CHECKPOINT)), f)
    log = (launch / "process.log").open("w", buffering=1)
    try:
        with tempfile.TemporaryDirectory(prefix="paper_replay_") as tmp:
            work = Path(tmp)
            with tarfile.open(ROOT / "runtime.tar.gz") as tar:
                tar.extractall(work, filter="data")
            from importlib.util import module_from_spec, spec_from_file_location
            spec = spec_from_file_location("bootstrap_env", work / "bootstrap_env.py")
            helpers = module_from_spec(spec)
            spec.loader.exec_module(helpers)
            deps = work / "deps"
            subprocess.run(helpers.pip_command(sys.executable, deps, work / "requirements_gpu.txt"),
                           check=True, stdout=log, stderr=subprocess.STDOUT)
            env = dict(os.environ, REPLAY_FROZEN=str(work / "frozen"),
                       PYTHONPATH=os.pathsep.join(map(str, [deps, work / "frozen", work / "frozen/src"])),
                       OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
            cmd = [sys.executable, str(work / "replay.py"), "--panel", str(work / "data/panel.jsonl"),
                   "--output-dir", str(output / "replay"), "--checkpoint", str(CHECKPOINT)]
            subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        result = {"status": "succeeded"}
    except BaseException as err:
        result = {"status": "failed", "exception": type(err).__name__, "detail": str(err)}
        raise
    finally:
        log.close()
        with (launch / "exit.json").open("w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
