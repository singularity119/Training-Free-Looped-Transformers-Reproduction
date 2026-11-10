"""Actual single-GPU OOM boundary, accum1, isolated fresh trial processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from .phase14_train import write_json


def scan(config):
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "config.json", config)
    trials = {}
    started = time.monotonic()

    def trial(loss, mb, shape="capacity"):
        name = f"{shape}_{loss.lower()}_mb{mb}"
        if name in trials:
            return trials[name]
        runtime = {k: config[k] for k in ("model_path", "data_root", "format_root", "scope",
                   "lr", "s_ref", "checkpoint_layers", "ce_chunk_size")}
        runtime.update(mode="microbatch_probe", probe_shape=shape, loss=loss,
                       microbatch=mb, engineering_batch_size=mb, natural_count=3 * mb,
                       beta=config["betas"].get(loss, 0), output_root=str(root / name))
        path = root / (name + "_config.json")
        write_json(path, runtime)
        write_json(root / "progress.json", {"stage": name, "unix_time": time.time(),
                                            "completed_trials": len(trials)})
        process = subprocess.run([sys.executable, "-m", "tflt.loopscope.phase14_train",
                                  "--config", str(path)], timeout=3600)
        if process.returncode:
            failure = root / name / "failure.json"
            d = json.loads(failure.read_text()) if failure.exists() else {}
            if not d.get("cuda_oom"):
                raise RuntimeError("NON_OOM_TRIAL_FAILURE:" + name)
            result = {"status": "OOM", "microbatch": mb, "accumulation": 1, "failure": d}
        else:
            d = json.loads((root / name / "result.json").read_text())
            expected_updates = 2 if shape == "capacity" else 3
            if d["updates"] != expected_updates or d["samples"] != expected_updates * mb:
                raise RuntimeError("CAPACITY_UPDATE_SAMPLE_COUNT")
            if d["accumulation_steps_full_batch"] != 1 or d["effective_batch"] != mb:
                raise RuntimeError("CAPACITY_ACCUM1_REQUIRED")
            if shape == "capacity" and (d["longest_sequence"] != 4352 or d["max_prompt_positions"] != 64):
                raise RuntimeError("CAPACITY_FIXED_SHAPE_MISMATCH")
            result = {"status": "SUCCESS", "microbatch": mb, "accumulation": 1, "result": d}
        trials[name] = result
        write_json(root / "trials.json", trials)
        return result

    reused = config.get("reuse_entry_result")
    if reused:
        d = json.loads(Path(reused).read_text())
        if config["scope"] != "LORA" or d["microbatch"] != 2 or d["effective_batch"] != 2 or d["updates"] != 2:
            raise RuntimeError("ENTRY_REUSE_CONTRACT")
        trials["capacity_sp_mb2"] = {"status": "SUCCESS", "microbatch": 2, "accumulation": 1,
                                     "result": d, "source": reused}
    low, high, mb = 0, None, 1
    while high is None:
        result = trial("SP", mb)
        if result["status"] == "OOM":
            high = mb
        else:
            low, mb = mb, mb * 2
    first_oom = high
    while high - low > 1:
        mid = (low + high) // 2
        if trial("SP", mid)["status"] == "SUCCESS":
            low = mid
        else:
            high = mid
    if low == 0:
        raise RuntimeError("NO_SUCCESSFUL_BATCH1")
    maxima = {"SP": low}
    boundaries = {"SP": {"maximum_success": low, "minimum_observed_oom": high,
                           "first_exponential_oom": first_oom}}
    for loss in ("CE", "FROB"):
        if trial(loss, low)["status"] == "SUCCESS":
            maxima[loss] = low
            boundaries[loss] = {"maximum_verified_success": low, "own_oom_boundary": None,
                                "note": "verified at SP limiting boundary; not separately expanded"}
        else:
            lower, upper = 0, low
            while upper - lower > 1:
                mid = (lower + upper) // 2
                if trial(loss, mid)["status"] == "SUCCESS":
                    lower = mid
                else:
                    upper = mid
            if lower == 0:
                raise RuntimeError("NO_SUCCESSFUL_BATCH1:" + loss)
            maxima[loss] = lower
            boundaries[loss] = {"maximum_success": lower, "minimum_observed_oom": upper}
    recommendations = {}
    for loss, maximum in maxima.items():
        successful = [v for k, v in trials.items() if k.startswith(f"capacity_{loss.lower()}_")
                      and v["status"] == "SUCCESS"]
        headroom = [v["microbatch"] for v in successful if
                    v["result"]["peak_reserved_bytes"] <= .9 * v["result"]["device_memory_bytes"]]
        safe = max(headroom) if headroom else max(1, int(maximum * .8))
        if not headroom:
            if trial(loss, safe)["status"] != "SUCCESS":
                raise RuntimeError("SAFE_CANDIDATE_UNEXPECTED_OOM")
        throughputs = {}
        for mb in sorted({safe, max(1, safe // 2)}):
            t = trial(loss, mb, "natural")
            if t["status"] != "SUCCESS":
                raise RuntimeError("NATURAL_UNEXPECTED_OOM")
            d = t["result"]
            seconds = sum(x["update_seconds"] for x in d["update_metrics"][1:])
            tokens = d["supervised_tokens"] - d["update_metrics"][0]["supervised_tokens"]
            throughputs[mb] = tokens / seconds
        recommendations[loss] = {"capacity_safe_candidate": safe,
            "natural_tokens_per_second": throughputs,
            "natural_best_tested_mb": max(throughputs, key=throughputs.get)}
    result = {"scope": config["scope"], "boundaries": boundaries, "recommendations": recommendations,
              "trials": trials, "elapsed_seconds_total": time.monotonic() - started,
              "numerical_alignment": "BF16 mb1/mb2 2pct criterion unresolved; resource measurement only",
              "natural_members": "first 3*mb examples in fixed train prefix per config, no dev; variable sample count"}
    write_json(root / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    try:
        scan(config)
    except Exception as exc:
        root = Path(config["output_root"])
        if root.exists():
            write_json(root / "failure.json", {"error_type": type(exc).__name__, "code": str(exc)})
        raise
