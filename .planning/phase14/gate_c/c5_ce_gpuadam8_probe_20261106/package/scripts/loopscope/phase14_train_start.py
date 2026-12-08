#!/usr/bin/env python3
"""Nebula Gate B bootstrap: user-designated read-only OSS model and receipts."""
import argparse
import datetime
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

PREFIX = "deltalake/other_sample/users/557030/tflt/phase14"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    mount = Path(config.get("oss_mount", "/data/oss_bucket_0"))
    if not (mount / PREFIX / "data/a5_jinja_20261104T165600Z/summary.json").is_file():
        raise RuntimeError("ACCEPTED_A_MOUNT_NOT_VISIBLE")
    gate = config.get("gate", "b")
    if gate not in {"b", "c"}:
        raise RuntimeError("UNKNOWN_GATE")
    root = mount / PREFIX / ("gate_" + gate) / config["run_id"]
    boot = root / "bootstrap"
    if config.get("mode") == "distributed":
        boot = boot / ("node" + os.environ["RANK"])
    boot.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write(boot / "started.json", {"run_id": config["run_id"], "pid": os.getpid(),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_mount": str(mount), "platform": "NEBULA", "description": config["description"]})
    try:
        # Probe CUDA in a short-lived process. Keeping the bootstrap's CUDA
        # context alive otherwise adds non-training memory on local GPU 0.
        probe = '''import json, sys, torch, transformers
print(json.dumps({"python": sys.version, "torch": torch.__version__,
 "transformers": transformers.__version__, "cuda": torch.version.cuda,
 "available": torch.cuda.is_available(), "gpu_count": torch.cuda.device_count(),
 "gpus": [{"name": torch.cuda.get_device_name(i),
           "total_memory": torch.cuda.get_device_properties(i).total_memory}
          for i in range(torch.cuda.device_count())]}))
'''
        checked = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                 text=True, timeout=120, check=True)
        runtime_info = json.loads(checked.stdout)
        runtime_info["cuda_probe_process_exited_before_training"] = True
        write(boot / "runtime.json", runtime_info)
        if not runtime_info["available"] or runtime_info["gpu_count"] != config["gpus_per_worker"]:
            raise RuntimeError("GPU_ALLOCATION_MISMATCH")
        metadata = json.loads((config_path.parent / "model_source.json").read_text())
        if metadata["source"] != "USER_DESIGNATED_PHASE13_OSS" or metadata["revision"] != "UNVERIFIED_OSS_COPY":
            raise RuntimeError("MODEL_SOURCE_IDENTITY_MISMATCH")
        expected_uri = "oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/"
        if metadata["oss_uri"] != expected_uri:
            raise RuntimeError("USER_DESIGNATED_MODEL_PATH_MISMATCH")
        model_root = mount / metadata["oss_uri"].removeprefix("oss://sampool-bucket/")
        source_config = json.loads((model_root / "config.json").read_text())
        files = [{"filename": p.name, "bytes": p.stat().st_size} for p in sorted(model_root.iterdir())
                 if p.is_file() and p.suffix in {".safetensors", ".json", ".txt"}]
        write(boot / "model_source.json", {**metadata, "mount": str(model_root), "files": files,
                                           "model_config": source_config, "read_only": True})
        from transformers import AutoTokenizer
        data_tokenizer_root = mount / PREFIX / "data/a5_jinja_20261104T165600Z/tokenizer"
        data_tokenizer = AutoTokenizer.from_pretrained(data_tokenizer_root, local_files_only=True)
        source_tokenizer = AutoTokenizer.from_pretrained(model_root, local_files_only=True)
        compatibility = {"vocab_equal": data_tokenizer.get_vocab() == source_tokenizer.get_vocab(),
            "special_token_map_equal": data_tokenizer.special_tokens_map == source_tokenizer.special_tokens_map,
            "special_token_ids_equal": data_tokenizer.all_special_ids == source_tokenizer.all_special_ids,
            "data_tokenizer_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "data_vocab_size": len(data_tokenizer), "model_vocab_size": source_config["vocab_size"],
            "model_type": source_config["model_type"],
            "eos_compatible": source_config["eos_token_id"] == data_tokenizer.eos_token_id,
            "bos_compatible": source_config.get("bos_token_id") == data_tokenizer.bos_token_id,
            "training_tokenizer": str(data_tokenizer_root)}
        write(boot / "tokenizer_compatibility.json", compatibility)
        if not all(compatibility[k] for k in ("vocab_equal", "special_token_map_equal", "special_token_ids_equal", "eos_compatible")):
            raise RuntimeError("MODEL_DATA_TOKENIZER_INCOMPATIBLE")
        if max(data_tokenizer.get_vocab().values()) >= source_config["vocab_size"] or source_config["model_type"] != "qwen3":
            raise RuntimeError("MODEL_DATA_CONFIG_INCOMPATIBLE")
        package = config_path.parent
        env = os.environ.copy()
        env["PYTHONPATH"] = str(package / "src")
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["HF_HUB_OFFLINE"] = "1"
        env["OMP_NUM_THREADS"] = "8"
        if config.get("mode") == "distributed":
            if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["RANK"]) not in (0, 1):
                raise RuntimeError("EXPECTED_TWO_NODE_LAUNCHER_ENV")
            launch_env = {key: os.environ[key] for key in ("WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT")}
            write(boot / "node_launch.json", launch_env)
            runtime = dict(config, model_path=str(model_root),
                data_root=str(mount / PREFIX / "data/a5_jinja_20261104T165600Z"),
                format_root=str(mount / PREFIX / config["format_relative"]),
                output_root=str(mount / PREFIX / ("train/gate_" + gate) / config["run_id"]))
            runtime_path = boot / "distributed_runtime.json"
            write(runtime_path, runtime)
            command = [sys.executable, "-m", "torch.distributed.run", "--nnodes=2", "--nproc_per_node=8",
                "--node_rank=" + launch_env["RANK"], "--master_addr=" + launch_env["MASTER_ADDR"],
                "--master_port=" + launch_env["MASTER_PORT"], "--max_restarts=0",
                "-m", "tflt.loopscope.phase14_distributed", "--config", str(runtime_path)]
            write(boot / "command.json", {"command": command, "timeout_seconds": config["compute_timeout_seconds"]})
            subprocess.run(command, env=env, timeout=config["compute_timeout_seconds"], check=True)
        elif config.get("mode") == "reload":
            previous = mount / PREFIX / config["checkpoint_relative"]
            scratch = Path("/tmp") / config["run_id"]
            checkpoint = scratch / "checkpoint"
            checkpoint.mkdir(parents=True, exist_ok=False)
            for filename in ("weights.pt", "config.json"):
                shutil.copyfile(previous / filename, checkpoint / filename)
            shutil.copyfile(previous.parent / "synthetic_reference.pt", scratch / "synthetic_reference.pt")
            command = [sys.executable, str(package / "scripts/loopscope/phase14_preflight.py"),
                "--model-path", str(model_root), "--output", str(root / "reload"), "--reload", str(checkpoint)]
            write(boot / "reload_command.json", {"command":command,"source_checkpoint":str(previous),"source_read_only":True})
            subprocess.run(command, env=env, timeout=1800, check=True)
            write(boot / "reload.json", json.loads((scratch / "reload.json").read_text()))
        elif config.get("mode", "preflight") == "preflight":
            sys.path.insert(0, str(package / "src"))
            from tflt.loopscope.phase14_train import numerical_preflight
            write(boot / "numerical_preflight.json", numerical_preflight("cuda"))
            command = [sys.executable, str(package / "scripts/loopscope/phase14_preflight.py"),
                       "--model-path", str(model_root), "--output", str(root / "preflight")]
            if config.get("scopes"):
                command += ["--scopes"] + config["scopes"]
            write(boot / "command.json", {"command": command, "timeout_seconds": config.get("compute_timeout_seconds", 1800)})
            result = subprocess.run(command, env=env, timeout=config.get("compute_timeout_seconds", 1800))
            if result.returncode:
                raise RuntimeError("PREFLIGHT_CHILD_FAILED")
        else:
            # Each child recreates the initial model and its optimizer. Multiple
            # declared jobs here are serial; this does not create cloud tasks.
            for index, work in enumerate(config["workloads"]):
                runtime = dict(work)
                runtime.update(model_path=str(model_root),
                    data_root=str(mount / PREFIX / "data/a5_jinja_20261104T165600Z"),
                    format_root=str(mount / PREFIX / config["format_relative"]),
                    output_root=str(mount / PREFIX / "train/gate_b" / config["run_id"] / work["name"]))
                runtime_path = root / ("runtime_" + str(index) + ".json")
                write(runtime_path, runtime)
                module = ("tflt.loopscope.phase14_microbatch" if work["mode"] == "microbatch_scan"
                          else "tflt.loopscope.phase14_train")
                if work["mode"] == "capacity_scan":
                    module = "tflt.loopscope.phase14_capacity"
                command = [sys.executable, "-m", module, "--config", str(runtime_path)]
                write(boot / ("command_" + str(index) + ".json"), {"command": command,
                    "timeout_seconds": config["compute_timeout_seconds"], "workload": work["name"]})
                result = subprocess.run(command, env=env, timeout=config["compute_timeout_seconds"])
                if result.returncode:
                    raise RuntimeError("TRAIN_CHILD_FAILED:" + work["name"])
        write(boot / "complete.json", {"exit_code": 0, "elapsed_seconds": time.monotonic() - started})
    except Exception as exc:
        write(boot / "failure.json", {"error_type": type(exc).__name__,
            "code": str(exc) if isinstance(exc, RuntimeError) else "BOOTSTRAP_EXCEPTION",
            "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
