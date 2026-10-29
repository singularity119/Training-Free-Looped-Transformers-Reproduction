#!/usr/bin/env python3
"""Fresh Lingjing bootstrap for followup acquisition on one or two GPU nodes."""
from __future__ import annotations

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

BENCHMARKS = ("autologi", "aime2025", "zebralogic", "livecodebench", "supergpqa")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_step(command, deadline, **kwargs):
    require(deadline > time.monotonic(), "bootstrap operational deadline expired")
    child = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        code = child.wait(timeout=max(1, deadline - time.monotonic()))
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        raise


def validate_config(config):
    phase, cards = config["phase"], config["total_cards"]
    require(phase in ("preflight", "formal"), "unknown followup phase")
    family = config.get("gpu_family", "H20")
    if family == "A100":
        require(phase == "formal" and cards in (6, 16) and config["packing"] == 3,
                "A100 continuation requires six or sixteen cards and packing three")
        if cards == 6:
            require(config.get("quota_project") is None and config.get("gpus_per_node") == 1,
                    "six-card A100 profile requires default pool and single-GPU nodes")
        else:
            require(config["quota_project"] == "a100_agi_large_16", "quota group differs")
    else:
        require(family == "H20", "unsupported GPU family")
        require(cards == (1 if phase == "preflight" else 8), "phase/card boundary differs")
        require(config["quota_project"] == "h20_agi_large_16", "quota group differs")
    require(config["packing"] in ((3,) if family == "A100" else (1, 2)) and (phase != "preflight" or config["packing"] == 1),
            "packing outside authorized independent-slot envelope")
    require(config["model"] == "Qwen/Qwen3-4B-Instruct-2507" and
            config["model_revision"] == "UNVERIFIED_OSS_COPY", "frozen model provenance differs")
    require(type(config["timeout_seconds"]) is int and config["timeout_seconds"] > 0,
            "operational timeout must be explicit positive seconds")
    if phase == "formal":
        require(set(config["inference_files"]) == set(BENCHMARKS), "inference whitelist differs")
        for benchmark, path in config["inference_files"].items():
            path = Path(path)
            require(path.is_absolute() and "inference" in path.parts and
                    path.name == ("supergpqa_5shot_cot.jsonl" if benchmark == "supergpqa" else benchmark + ".jsonl"),
                    "formal input is not an exact inference filename")
        require(bool(config.get("preflight_root")) or config.get("preflight_status") == "USER_WAIVED_LONG_PREFLIGHT",
                "formal requires completed preflight evidence or explicit user waiver")
    return phase, cards


def admit_formal(config):
    plan = config.get("packing2_plan")
    if config["packing"] in (2, 3):
        fraction, combined = (.23, .69) if config["packing"] == 3 else (.35, .70)
        require(config["packing"] != 3 or config.get("gpu_family") == "A100",
                "packing three is restricted to the explicit A100 profile")
        # This bootstrap is standalone: the runtime archive is not extracted yet.
        # Workers validate the complete stdlib policy before importing torch.
        require(isinstance(plan, dict) and plan.get("schema") == "loopscope.phase12.followup.packing.v1"
                and plan.get("status") == "PREPARED_UNMEASURED"
                and plan.get("authority") == "direct_user_prepare_only_20261029"
                and plan.get("submission_authorized") is False
                and plan.get("packing") == config["packing"] and plan.get("total_cards") == config["total_cards"]
                and plan.get("gpu_family", "H20") == config.get("gpu_family", "H20")
                and plan.get("per_process_memory_fraction") == fraction
                and plan.get("total_allocator_fraction") == combined
                and plan.get("minimum_whole_card_headroom_fraction") == .20
                and plan.get("allocator_config") == "backend:native,expandable_segments:True"
                and plan.get("speedup") == "UNMEASURED",
                "independent-slot packing requires the explicit prepared resource plan")
    if config.get("preflight_status") == "USER_WAIVED_LONG_PREFLIGHT":
        require(config.get("preflight_waiver", {}).get("authority") == "direct_user_instruction_20261028"
                and (config["packing"] == 1 or plan is not None) and not config.get("preflight_root"),
                "explicit user waiver requires packing one or explicit prepared plan; no claimed preflight success")
        return {"status": "USER_WAIVED_LONG_PREFLIGHT", "long_budget_memory_and_throughput": "UNMEASURED",
                "packing2_plan": plan}
    admission = json.loads((Path(config["preflight_root"]) / "preflight_complete.json").read_text())
    require(admission["status"] == "LONG_PREFLIGHT_COMPLETE" and
            admission["source_commit"] == config["source_commit"] and admission["packing"] == 1,
            "formal preflight runtime/admission differs")
    return admission


def validate_preflight(summary):
    cells = {"native", "loop_k2", "current_t_k2_l05", "loop_k3", "fixed_t0_k3_l09"}
    require(summary["status"] == "RAW_COMPLETE" and summary.get("engineering_synthetic") is True,
            "preflight worker did not complete synthetic acquisition")
    require(summary.get("full_length_forced_verified") is True and
            set(summary.get("long_budget_coverage", [])) == {32768, 38912},
            "preflight has not proved both long output budgets")
    require(summary.get("oom_count") == 0 and summary["memory_headroom_fraction"] >= .2,
            "preflight worker lacks OOM-free twenty percent headroom")
    cases = summary["preflight_cases"]
    require({case["cell_key"] for case in cases} == cells, "preflight did not cover all frozen arms")
    require(all(case["processor_order_verified"] is True for case in cases),
            "preflight sampling processor order not verified")
    for cell, limit in (("native", 32768), ("current_t_k2_l05", 38912), ("fixed_t0_k3_l09", 38912)):
        require(any(case["cell_key"] == cell and case["max_new_tokens"] == limit and case["min_new_tokens"] == limit and
                    case["generated_token_count"] == limit and case["prompt_token_length"] >= 5419
                    for case in cases), "long preflight ended early or omitted prompt tail")
    return summary


def wait_file(path, root, deadline):
    """Wait for a closed peer receipt, aborting on an explicit peer failure."""
    while not path.exists():
        failures = list((root / "bootstrap").glob("node-*/failure.json")) + list((root / "runs").glob("node-*/failure.json"))
        require(not failures, "peer failed: " + str(failures[:1]))
        if time.monotonic() >= deadline:
            raise TimeoutError("formal deadline waiting for " + str(path))
        time.sleep(1)


def allocation_topology(environ, cards, local_cards=None):
    world, rank, local = (int(environ.get(key, default)) for key, default in
                          (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")))
    local_cards = min(8, cards) if local_cards is None else local_cards
    require(type(local_cards) is int and local_cards > 0 and cards % local_cards == 0,
            "invalid configured local GPU count")
    require(world == cards and 0 <= rank < cards and local == rank % local_cards,
            "platform rank topology differs from the authorized GPU count")
    if "LOCAL_WORLD_SIZE" in environ:
        require(int(environ["LOCAL_WORLD_SIZE"]) == local_cards, "platform local world size differs")
    return rank, local, rank // local_cards, cards // local_cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise KeyboardInterrupt("followup bootstrap received " + signal.Signals(signum).name)
    signal.signal(signal.SIGTERM, terminate)
    root = args.root
    config = json.loads((root / "experiment.json").read_text())
    phase, cards = validate_config(config)
    rank, local, node, nodes = allocation_topology(os.environ, cards, config.get("gpus_per_node"))
    if local:
        print(json.dumps({"event": "PLATFORM_NONLEADER_EXIT", "rank": rank}), flush=True)
        return
    log = root / "bootstrap" / ("node-%02d" % node)
    log.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    deadline = began + config["timeout_seconds"]
    try:
        write_json(log / "allocation.json", {"hostname": os.uname().nodename,
            "phase": phase, "cards": cards, "node": node, "nodes": nodes, "packing": config["packing"],
            "environment": {key: os.environ.get(key) for key in
                ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target_gold_loaded": False})
        if phase == "formal":
            admission = admit_formal(config)
            write_json(log / "preflight_admission.json", admission)
            require(config["packing"] == 1 or config.get("packing2_plan") is not None,
                    "independent-slot packing requires an explicit prepared resource plan")
        work = Path(tempfile.mkdtemp(prefix="phase12-followup-"))
        with tarfile.open(root / "runtime.tar.gz") as archive:
            archive.extractall(work, filter="data")
        info = json.loads((work / "bundle-info.json").read_text())
        require(info["source_commit"] == config["source_commit"], "runtime source differs from config")
        protected = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
            if d.metadata["Name"].lower().replace("_", "-").startswith(("torch", "triton", "nvidia", "cuda", "flash"))}
        constraints = work / "accelerator-constraints.txt"
        constraints.write_text("".join(f"{key}=={value}\n" for key, value in sorted(protected.items())))
        env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
        with (log / "install.log").open("x") as stream:
            run_step([sys.executable, "-m", "pip", "install", "transformers==4.51.3", "jinja2==3.1.6",
                "--constraint", str(constraints)], deadline, env=env, stdout=stream, stderr=subprocess.STDOUT)
        require(all(importlib.metadata.version(name) == version for name, version in protected.items()),
                "image accelerator dependency changed")
        model = Path(config["model_mount"])
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            require((model / name).is_file(), "missing model/tokenizer file " + name)
        index = model / "model.safetensors.index.json"
        weight_files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        require(all((model / name).is_file() and (model / name).stat().st_size > 0 for name in weight_files),
                "model weight files unavailable")
        inference = work / "inference"
        inference.mkdir()
        if phase == "formal":
            for benchmark in BENCHMARKS:
                shutil.copyfile(config["inference_files"][benchmark], inference / (benchmark + ".jsonl"))
            if config.get("packing2_plan") is not None:
                write_json(work / "packing_plan.json", config["packing2_plan"])
            if config.get("population_plan") is not None:
                write_json(work / "population_plan.json", config["population_plan"])
        else:
            write_json(work / "preflight_specs.json", config["preflight_specs"])
        write_json(log / "ready.json", {"source_commit": info["source_commit"], "model_mount": str(model),
            "model_revision": "UNVERIFIED_OSS_COPY", "model_weight_files": sorted(weight_files),
            "phase": phase, "inference_files": config["inference_files"] if phase == "formal" else [],
            "protected_accelerator_versions": protected, "target_gold_loaded": False})
        scripts = work / "scripts/loopscope"
        if phase == "formal" and node == 0:
            run_step([sys.executable, str(scripts / "phase12_followup_seal.py"), "prepare",
                "--inference-dir", str(inference), "--root", str(root),
                "--source-commit", info["source_commit"]], deadline, env=env)
        elif phase == "formal":
            wait_file(root / "recovery_ready.json", root, deadline)
        command = [sys.executable, str(scripts / "phase12_followup_launch.py"),
            "--inference-dir", str(inference), "--model-dir", str(model), "--output-dir", str(root / "runs"),
            "--total-gpus", str(cards), "--packing", str(config["packing"]),
            "--gpu-family", config.get("gpu_family", "H20"),
            "--gpus-per-node", str(config.get("gpus_per_node", min(8, cards))),
            "--source-commit", info["source_commit"], "--timeout-seconds", str(max(1, int(deadline-time.monotonic())))]
        if phase == "preflight":
            command += ["--preflight-specs", str(work / "preflight_specs.json")]
        else:
            command += ["--selection-file", str(root / "selection.json")]
            if config.get("packing2_plan") is not None:
                command += ["--packing-plan", str(work / "packing_plan.json")]
            if config.get("population_plan") is not None:
                command += ["--population-plan", str(work / "population_plan.json")]
        run_step(command, deadline, env=env)
        if phase == "preflight":
            worker = json.loads((root / "runs/worker-00-slot-00/summary.json").read_text())
            validate_preflight(worker)
            node = json.loads((root / "runs/node-00/complete.json").read_text())
            write_json(root / "preflight_complete.json", {"status": "LONG_PREFLIGHT_COMPLETE",
                "source_commit": info["source_commit"], "packing": 1, "cards": 1,
                "worker_summary": str(root / "runs/worker-00-slot-00/summary.json"),
                "long_budget_coverage": worker["long_budget_coverage"],
                "memory_headroom_fraction": worker["memory_headroom_fraction"],
                "peak_sampled_memory_used_mib_by_gpu": node["peak_sampled_memory_used_mib_by_gpu"],
                "elapsed_seconds": time.monotonic()-began, "target_gold_loaded": False})
        else:
            for peer in range(nodes):
                wait_file(root / "runs" / ("node-%02d" % peer) / "complete.json", root, deadline)
            if node == 0:
                run_step([sys.executable, str(scripts / "phase12_followup_seal.py"), "close",
                    "--inference-dir", str(inference), "--root", str(root),
                    "--source-commit", info["source_commit"]], deadline, env=env)
            else:
                wait_file(root / "formal_complete.json", root, deadline)
    except BaseException as exc:
        write_json(log / "failure.json", {"status": "FOLLOWUP_ATTEMPT_FAILED", "phase": phase,
            "exception_type": type(exc).__name__, "reason": str(exc),
            "elapsed_seconds": time.monotonic()-began, "target_gold_loaded": False})
        raise


if __name__ == "__main__":
    main()
