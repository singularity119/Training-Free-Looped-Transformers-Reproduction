"""Bounded single-GPU engineering scan; subprocess isolation for each trial."""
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
    started = time.monotonic()
    trials, skipped = {}, []
    scope = config["scope"]
    capacity = {}

    def child(name, mode, loss="SP", mb=2, shape="capacity"):
        runtime = {key: config[key] for key in ("model_path", "data_root", "format_root",
                   "scope", "lr", "s_ref", "checkpoint_layers", "ce_chunk_size", "betas")}
        runtime.update(mode=mode, loss=loss, microbatch=mb, beta=config["betas"].get(loss, 0),
                       probe_shape=shape, output_root=str(root / name))
        config_path = root / (name + "_config.json")
        write_json(config_path, runtime)
        write_json(root / "progress.json", {"stage": name, "elapsed_seconds": time.monotonic() - started,
                                           "unix_time": time.time(), "completed_trials": len(trials)})
        process = subprocess.run([sys.executable, "-m", "tflt.loopscope.phase14_train",
                                  "--config", str(config_path)], timeout=3600)
        if process.returncode:
            failure = root / name / "failure.json"
            info = json.loads(failure.read_text()) if failure.exists() else {}
            if not info.get("cuda_oom"):
                raise RuntimeError("MICROBATCH_CHILD_FAILED:" + name)
            trials[name] = {"status": "OOM", "microbatch": mb, "loss": loss, "shape": shape}
            write_json(root / "trials.json", trials)
            return None
        result = json.loads((root / name / "result.json").read_text())
        trials[name] = {"status": "COMPLETE", "microbatch": mb, "loss": loss,
                        "shape": shape, "result": result}
        write_json(root / "trials.json", trials)
        return result

    reuse = config.get("reuse_canary_root")
    if reuse:
        prior = Path(reuse)
        result = json.loads((prior / "lora_sp_mb2_capacity/result.json").read_text())
        check = json.loads((prior / "lora_mb2_alignment/result.json").read_text())
        if scope != "LORA" or check["scope"] != scope or result["microbatch"] != 2:
            raise ValueError("CANARY_REUSE_IDENTITY")
        if result["updates"] != 2 or result["engineering_constant_nonzero_lr"] != config["lr"]:
            raise ValueError("CANARY_REUSE_UPDATE_CONTRACT")
        capacity[2] = result
        trials["reused_mb2"] = {"status": "REUSED", "source": str(prior), "result": result}
    else:
        child("alignment_mb2", "microbatch_check", mb=2)

    # Conservative affine extrapolation from mb1 and measured full-length peaks.
    baseline = config["baseline_peak_reserved_bytes"]
    max_safe = 1
    for mb in (2, 4, 8, 16, 32):
        if capacity and mb not in capacity:
            previous_mb = max(capacity)
            previous = capacity[previous_mb]
            current = previous["peak_reserved_bytes"]
            slope = max((current - baseline) / (previous_mb - 1), baseline * 0.02)
            predicted = max(current, baseline + slope * (mb - 1)) * 1.05
            limit = previous["device_memory_bytes"] * 0.9
            if predicted > limit:
                skipped.append({"mb": mb, "predicted_reserved_bytes": predicted,
                                "limit_bytes": limit, "reason": "predicted_less_than_10pct_headroom"})
                break
        result = capacity.get(mb)
        if result is None:
            result = child(f"capacity_sp_mb{mb}", "microbatch_probe", mb=mb)
        if result is None:
            break
        capacity[mb] = result
        if result["longest_sequence"] != 4352 or result["max_prompt_positions"] != 64:
            raise ValueError("CAPACITY_SHAPE_CHANGED")
        used = max(result["peak_reserved_bytes"], max(x["device_used_bytes"] for x in result["update_metrics"]))
        if used > result["device_memory_bytes"] * 0.9:
            skipped.append({"mb": mb, "reason": "completed_but_less_than_10pct_headroom"})
            break
        max_safe = mb
    if max_safe < 2:
        raise RuntimeError("NO_SAFE_MB2_CAPACITY")
    maxima = {"SP": max_safe}
    for loss in ("CE", "FROB"):
        mb = max_safe
        while mb >= 2:
            result = child(f"capacity_{loss.lower()}_mb{mb}", "microbatch_probe", loss, mb)
            if result is not None:
                used = max(result["peak_reserved_bytes"], max(x["device_used_bytes"] for x in result["update_metrics"]))
                if used <= result["device_memory_bytes"] * 0.9:
                    maxima[loss] = mb
                    break
            mb //= 2
        if loss not in maxima:
            raise RuntimeError("LOSS_NO_SAFE_MB2:" + loss)

    natural = {}
    for loss in ("CE", "SP", "FROB"):
        top = maxima[loss]
        natural[loss] = {}
        for mb in sorted({1, top // 2, top}):
            result = child(f"natural_{loss.lower()}_mb{mb}", "microbatch_probe", loss, mb, "natural")
            if result is None:
                raise RuntimeError("NATURAL_OOM_WITHIN_CAPACITY:" + loss)
            metrics = result["update_metrics"][1:]
            elapsed = sum(x["update_seconds"] for x in metrics)
            # Cumulative supervised count is converted to the final two updates.
            supervised = result["supervised_tokens"] - result["update_metrics"][0]["supervised_tokens"]
            natural[loss][mb] = {"supervised_tokens_per_second": supervised / elapsed,
                                 "valid_tokens_per_second": sum(x["valid_tokens"] for x in metrics) / elapsed,
                                 "steady_seconds": elapsed, "result": result}
    child(f"alignment_mb{max(maxima.values())}", "microbatch_check", mb=max(maxima.values()))
    recommendations = {}
    for loss, values in natural.items():
        key = lambda mb: (values[mb]["supervised_tokens_per_second"], -mb)
        recommendations[loss] = {"max_verified_safe_mb": maxima[loss],
            "throughput_best_mb": max(values, key=key),
            "recommended_mb_at_most16": max((mb for mb in values if mb <= 16), key=key)}
    result = {"scope": scope, "recommendations": recommendations, "natural": natural,
              "capacity_sp": capacity, "skipped": skipped, "trials": trials,
              "elapsed_seconds_total": time.monotonic() - started,
              "interpretation": "single GPU engineering only; effective batch32; global256 and 16DP unverified"}
    write_json(root / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    try:
        scan(config)
    except Exception as error:
        root = Path(config["output_root"])
        if root.exists():
            write_json(root / "failure.json", {"error_type": type(error).__name__,
                                               "code": str(error), "unix_time": time.time()})
        raise
