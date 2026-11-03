#!/usr/bin/env python3
"""Single-node Phase13 cloud bootstrap, input validation and independent workers."""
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


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Phase13 attempt deadline exhausted")
    return seconds


def stop_child(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def run_step(command, deadline, **kwargs):
    remaining(deadline)
    child = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        code = child.wait(timeout=remaining(deadline))
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        stop_child(child)
        raise
    remaining(deadline)


def validate_config(config):
    if config["mode"] not in ("preflight", "formal"):
        raise ValueError("mode must be preflight or formal")
    if config["gpu_family"] not in ("A100", "H20"):
        raise ValueError("only authorized GPU families may run")
    if config.get("panel_mode", "development640") not in ("development640", "gpqa_full448"):
        raise ValueError("unknown panel_mode")
    cards, packing = config["allocated_gpus"], config["packing"]
    indices, timeout = config["active_gpu_indices"], config["timeout_seconds"]
    if type(cards) is not int or cards < 1 or type(packing) is not int or packing < 1:
        raise ValueError("positive integer allocated_gpus and packing required")
    if (not isinstance(indices, list) or not indices or len(indices) != len(set(indices)) or
            any(type(i) is not int or not 0 <= i < cards for i in indices)):
        raise ValueError("active_gpu_indices must be unique allocated GPU indices")
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("positive integer deadline required")
    if config["mode"] == "preflight" and (timeout > 1740 or len(indices) != 1 or packing != 1):
        raise ValueError("preflight is one worker on one GPU and at most 1740 seconds")
    if config["mode"] == "formal" and not config.get("pairs_file"):
        raise ValueError("formal requires explicit pairs_file")
    for key in ("source_commit", "model_mount", "inference_mount", "gpqa_pool_mount"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError("missing configuration field: " + key)


def prepare_inputs(root):
    """Runs in a bounded subprocess after the frozen tokenizer is installed."""
    from transformers import AutoTokenizer
    from tflt.loopscope.phase13_runner import (
        ARMS, MAX_LENGTH, MAX_NEW_TOKENS, assignments, load_panel,
        load_selected_inputs, prepare_row)
    config = json.loads((root / "experiment.json").read_text())
    validate_config(config)
    model = Path(config["model_mount"])
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    index = model / "model.safetensors.index.json"
    weights = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    for name in weights:
        if not (model / name).is_file() or (model / name).stat().st_size == 0:
            raise FileNotFoundError(model / name)
    panel_mode = config.get("panel_mode", "development640")
    panel = load_panel(root / "panel.jsonl", panel_mode=panel_mode)
    rows = load_selected_inputs(panel, config["inference_mount"], config["gpqa_pool_mount"])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    inventory = []
    with (root / "bootstrap/prepared_inputs.jsonl").open("x", encoding="utf-8") as stream:
        for item, row in zip(panel, rows):
            prepared = prepare_row(row, tokenizer)
            ids = prepared["input_ids"]
            if not ids or len(ids) + MAX_NEW_TOKENS > MAX_LENGTH:
                raise ValueError("untruncated context overflow or empty input")
            if tokenizer.encode(prepared["prompt"], add_special_tokens=False) != ids:
                raise ValueError("rendered prompt/token IDs differ")
            entry = {key: item[key] for key in ("panel_index", "identity", "stratum", "detailed_diagnostic")}
            entry["prompt_token_length"] = len(ids)
            inventory.append(entry)
            stream.write(json.dumps(dict(entry, prompt=prepared["prompt"], input_ids=ids), ensure_ascii=False) + "\n")
    shortest = min(inventory, key=lambda row: (row["prompt_token_length"], row["panel_index"]))
    longest = min(inventory, key=lambda row: (-row["prompt_token_length"], row["panel_index"]))
    if config["mode"] == "preflight" and not config.get("pairs_file"):
        pairs = [{"panel_index": shortest["panel_index"], "identity": shortest["identity"], "cell_key": arm}
                 for arm in ARMS]
    else:
        source = Path(config["pairs_file"])
        if not source.is_absolute():
            source = root / source
        pairs = json.loads(source.read_text())
    # Validate and canonicalize before dispatch; worker applies the same ordering.
    pairs = [{"panel_index": item["panel_index"], "identity": item["identity"], "cell_key": arm}
             for item, arm in assignments(panel, pairs=pairs)]
    if config["mode"] == "preflight" and (len(pairs) != len(ARMS) or
            len({item["identity"] for item in pairs}) != 1 or
            {item["cell_key"] for item in pairs} != set(ARMS)):
        raise ValueError("preflight requires all six arms of exactly one declared identity")
    write_json(root / "bootstrap/selected_pairs.json", pairs)
    write_json(root / "bootstrap/input_inventory.json", {"status": f"ALL_{len(inventory)}_INPUTS_VALIDATED",
        "panel_mode": panel_mode,
        "source_commit": config["source_commit"], "target_gold_loaded": False,
        "model_revision": "UNVERIFIED_OSS_COPY", "model_mount": str(model),
        "model_weight_files": weights, "model_config": json.loads((model / "config.json").read_text()),
        "generation_config": json.loads((model / "generation_config.json").read_text()),
        "tokenizer_class": type(tokenizer).__name__, "tokenizer_special_ids": tokenizer.all_special_ids,
        "tokenizer_pad_id": tokenizer.pad_token_id, "input_count": len(inventory),
        "detailed_count": sum(item["detailed_diagnostic"] for item in inventory),
        "max_new_tokens": MAX_NEW_TOKENS, "shortest": shortest, "longest": longest,
        "rows": inventory, "selected_pair_count": len(pairs),
        "versions": {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "jinja2")}})


def close_workers(root, expected):
    records = []
    seen = set()
    summaries = []
    expected_set = {(p["panel_index"], p["identity"], p["cell_key"]) for p in expected}
    for worker in sorted((root / "runs").glob("worker-*")):
        summary = json.loads((worker / "summary.json").read_text())
        if summary["status"] != "RAW_COMPLETE" or summary["completed"] != summary["assigned_count"]:
            raise ValueError("worker did not close its assignment")
        summaries.append(dict(worker=worker.name, **summary))
        for path in sorted((worker / "records").glob("record-*.jsonl")):
            row = json.loads(path.read_text())
            pair = (row["panel_index"], row["identity"], row["cell_key"])
            if pair not in expected_set or pair in seen or row["status"] != "OK" or row["target_gold_loaded"] is not False:
                raise ValueError("unexpected, duplicate or invalid output pair")
            if len(row["generated_token_ids"]) != row["generated_token_count"] or row["generated_token_count"] > 8192:
                raise ValueError("output token count differs")
            if not row["runtime_evidence"]["cache_growth_closed"] or row["runtime_evidence"]["prefill_count"] != 1:
                raise ValueError("generation cache/prefill evidence incomplete")
            seen.add(pair)
            records.append({"panel_index": pair[0], "identity": pair[1], "cell_key": pair[2],
                "path": str(path), "generated_token_count": row["generated_token_count"],
                "elapsed_seconds": row["elapsed_seconds"],
                "peak_allocated_bytes": row["peak_allocated_bytes"],
                "peak_reserved_bytes": row["peak_reserved_bytes"]})
    if seen != expected_set:
        raise ValueError("output coverage differs from explicit assignment")
    return {"records": records, "worker_summaries": summaries, "pair_count": len(seen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare-inputs", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.prepare_inputs:
        prepare_inputs(args.root)
        return
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if local:
        return
    root, started = args.root, time.monotonic()
    log = root / "bootstrap"
    log.mkdir(parents=True, exist_ok=False)
    children, logs = [], []
    previous = {}
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Phase13 bootstrap received " + signal.Signals(signum).name)
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, interrupted)
    try:
        config = json.loads((root / "experiment.json").read_text())
        validate_config(config)
        cards = config["allocated_gpus"]
        if int(os.environ.get("RANK", "0")) != 0 or int(os.environ.get("WORLD_SIZE", "1")) != cards:
            raise ValueError("launcher requires exactly one node with declared allocated_gpus")
        if int(os.environ.get("LOCAL_WORLD_SIZE", str(cards))) != cards:
            raise ValueError("multi-node topology is not supported by this launcher")
        deadline = started + config["timeout_seconds"]
        write_json(log / "allocation.json", {"config": config, "hostname": os.uname().nodename,
            "environment": {key: os.environ.get(key) for key in
                ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target_gold_loaded": False})
        work = Path(tempfile.mkdtemp(prefix="phase13-"))
        with tarfile.open(root / "runtime.tar.gz") as archive:
            archive.extractall(work, filter="data")
        info = json.loads((work / "bundle-info.json").read_text())
        if info["source_commit"] != config["source_commit"]:
            raise ValueError("runtime source revision differs from experiment")
        protected = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
            if d.metadata["Name"].lower().replace("_", "-").startswith(("torch", "triton", "nvidia", "cuda", "flash"))}
        constraints = work / "accelerator-constraints.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in sorted(protected.items())))
        env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        with (log / "install.log").open("x") as stream:
            run_step([sys.executable, "-m", "pip", "install", "transformers==4.51.3", "jinja2==3.1.6",
                "--constraint", str(constraints)], deadline, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if any(importlib.metadata.version(name) != version for name, version in protected.items()):
            raise RuntimeError("image accelerator dependency changed")
        write_json(log / "accelerator_versions.json", protected)
        with (log / "gpu_inventory.txt").open("x") as stream:
            run_step(["nvidia-smi"], deadline, stdout=stream, stderr=subprocess.STDOUT)
        scripts = work / "scripts/loopscope"
        with (log / "input_validation.log").open("x") as stream:
            run_step([sys.executable, str(scripts / "phase13_start.py"), "--root", str(root), "--prepare-inputs"],
                deadline, env=env, stdout=stream, stderr=subprocess.STDOUT)
        pairs_path = log / "selected_pairs.json"
        pairs = json.loads(pairs_path.read_text())
        worker_count = len(config["active_gpu_indices"]) * config["packing"]
        if worker_count > len(pairs):
            raise ValueError("worker count exceeds selected pairs; reduce packing before submission")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible = visible.split(",") if visible else [str(i) for i in range(cards)]
        if max(config["active_gpu_indices"]) >= len(visible):
            raise ValueError("requested GPU indices exceed visible devices")
        (root / "runs").mkdir(exist_ok=False)
        commands = []
        for rank in range(worker_count):
            gpu_index = config["active_gpu_indices"][rank // config["packing"]]
            command = [sys.executable, str(scripts / "phase13_worker.py"), "--execute",
                "--panel", str(root / "panel.jsonl"), "--panel-mode", config.get("panel_mode", "development640"),
                "--pairs-json", str(pairs_path),
                "--inference-dir", config["inference_mount"], "--gpqa-pool", config["gpqa_pool_mount"],
                "--model-dir", config["model_mount"], "--output-dir", str(root / "runs" / f"worker-{rank:03d}"),
                "--rank", str(rank), "--world-size", str(worker_count),
                "--gpu-family", config["gpu_family"], "--source-commit", config["source_commit"]]
            commands.append({"rank": rank, "gpu_index": gpu_index, "cuda_visible_devices": visible[gpu_index], "command": command})
        write_json(log / "commands.json", commands)
        for item in commands:
            remaining(deadline)
            stream = (log / f"worker-{item['rank']:03d}.log").open("x")
            logs.append(stream)
            children.append(subprocess.Popen(item["command"], start_new_session=True,
                env=dict(env, CUDA_VISIBLE_DEVICES=item["cuda_visible_devices"]), stdout=stream, stderr=subprocess.STDOUT))
        while True:
            remaining(deadline)
            states = [child.poll() for child in children]
            if any(code is not None and code != 0 for code in states):
                raise RuntimeError("worker failed; exit codes=" + str(states))
            if all(code == 0 for code in states):
                break
            time.sleep(min(1, remaining(deadline)))
        closure = close_workers(root, pairs)
        remaining(deadline)
        write_json(root / "attempt_complete.json", {"status": "RAW_AND_BLIND_EXTRACTION_COMPLETE",
            "mode": config["mode"], "source_commit": config["source_commit"],
            "elapsed_seconds": time.monotonic()-started, "allocated_gpus": cards,
            "active_gpus": len(config["active_gpu_indices"]), "packing": config["packing"],
            "worker_count": worker_count, "target_gold_loaded": False, **closure})
    except BaseException as exc:
        for child in children:
            stop_child(child)
        write_json(log / "failure.json", {"status": "ATTEMPT_FAILED", "exception_type": type(exc).__name__,
            "reason": str(exc), "elapsed_seconds": time.monotonic()-started,
            "worker_exit_codes": [child.poll() for child in children], "target_gold_loaded": False})
        raise
    finally:
        for stream in logs:
            stream.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
