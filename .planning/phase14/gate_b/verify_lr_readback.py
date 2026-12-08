"""Verify DP CE LR pilots or the explicitly configured FULL regularizer pair."""
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys

repo = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("phase14_loss", repo / "src/tflt/loopscope/phase14_loss.py")
loss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loss)
bundle = Path(sys.argv[1]).resolve()
readback = bundle / "readback"
workloads = json.loads((bundle / "package/config.json").read_text())["workloads"]
beta_mode = len(sys.argv) == 3 and sys.argv[2] in ("--full-frob-beta", "--full-sp-beta")
beta_loss = "SP" if beta_mode and sys.argv[2] == "--full-sp-beta" else "FROB"
assert len(sys.argv) == 2 or beta_mode
assert len(workloads) == 2
if beta_mode:
    expected_betas = ([0.029157070459789915, 0.2915707045978992] if beta_loss == "SP"
                      else [0.013247337533401583, 0.13247337533401585])
    assert sorted(w["beta"] for w in workloads) == expected_betas
    assert all(w["scope"] == "FULL" and w["lr"] == 1e-5 and w["loss"] == beta_loss
               and w["s_ref"] == 846.3500939524337 and w["microbatch"] == 16 for w in workloads)
else:
    assert sorted(w["lr"] for w in workloads) == [5e-6, 1e-5]
summary, baselines, memberships, inputs = [], [], [], []
for work in workloads:
    name, scope, peak = work["name"], work["scope"], work["lr"]
    mb = work.get("microbatch", 32)
    gb, updates = mb * 16, 8192 // (mb * 16)
    assert work.get("accumulation", 1) == 1 and work["mode"] == "distributed_lr"
    assert work["loss"] == (beta_loss if beta_mode else "CE")
    read = lambda suffix: json.loads((readback / (name + suffix)).read_text())
    data = read("_result.json")
    member = read("_rank00_membership.json")
    schedule = read("_rank00_learning_rates.json")
    checkpoint = read("_checkpoint_config.json")
    assert (data["world"], data["microbatch_per_rank"], data["accumulation"], data["global_batch"]) == (16, mb, 1, gb)
    assert sorted(rank["rank"] for rank in data["ranks"]) == list(range(16))
    expected = loss.lr_sequence(8192, peak, gb)
    assert len(schedule) == updates and schedule[0] == peak and schedule[-1] == 0
    # macOS/Linux libm cosine may differ by one FP64 ULP.
    assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-20) for a, b in zip(schedule, expected))
    assert checkpoint["scope"] == scope and checkpoint["metadata"]["lr"] == peak
    assert data["config"]["loss"] == checkpoint["metadata"]["loss"] == work["loss"]
    if beta_mode:
        for key in ("beta", "s_ref"):
            assert data["config"][key] == checkpoint["metadata"][key] == work[key]
    for rank in data["ranks"]:
        assert len(rank["records"]) == updates
        assert rank["optimizer"]["master_dtype"] == "float32" and rank["optimizer"]["master_device"] == "cpu"
        assert rank["baseline_dev"] == data["baseline_dev"] and rank["dev"] == data["dev"]
        for i, record in enumerate(rank["records"]):
            assert (record["samples"], record["global_samples"], record["global_unique_members"]) == (mb, gb, gb)
            assert record["lr"] == schedule[i] and record["sync_max_error"] == 0
            assert all(math.isfinite(record[key]) for key in ("ce", "gradient_norm", "complete_step_seconds"))
            if beta_mode:
                assert math.isfinite(record["regularizer"]) and record["regularizer"] >= 0
                assert record["microsteps_completed"] == record["optimizer_steps_this_update"] == 1
    records = [record for rank in data["ranks"] for record in rank["records"]]
    assert sum(record["samples"] for record in records) == 8192
    assert sum(record["local_supervised_tokens"] for record in records) == member["global"]["lr"]["supervised_tokens"] == 3407435
    assert sum(record["local_valid_tokens"] for record in records) == member["global"]["lr"]["total_tokens"] == 4065213
    for i in range(updates):
        rows = [rank["records"][i] for rank in data["ranks"]]
        assert sum(row["local_supervised_tokens"] for row in rows) == rows[0]["global_supervised_tokens"]
        assert sum(row["local_valid_tokens"] for row in rows) == rows[0]["global_valid_tokens"]
        assert len({row["ce"] for row in rows}) == 1
    for evaluation in (data["baseline_dev"], data["dev"]):
        assert evaluation["samples"] == 1500 and evaluation["tokens"] == 614488
        assert sum(v["tokens"] for v in evaluation["segments"].values()) == evaluation["tokens"]
        assert math.isclose(evaluation["token_weighted_ce"], evaluation["ce_sum"] / evaluation["tokens"], rel_tol=1e-12)
        assert math.isclose(sum(v["ce_sum"] for v in evaluation["segments"].values()), evaluation["ce_sum"], rel_tol=1e-6)
    uri = ("oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/train/gate_b/"
           + bundle.name + "/" + name + "/checkpoint/weights.pt")
    result = subprocess.run(["/Users/singularity/.local/bin/ossutil", "stat", uri,
        "--endpoint", "oss-cn-zhangjiakou.aliyuncs.com", "--retry-times", "0"], capture_output=True, text=True, timeout=25)
    result.check_returncode()
    size = re.search(r"Content-Length\s*:\s*(\d+)", result.stdout, re.I)
    (readback / (name + "_checkpoint_presence.json")).write_text(json.dumps({
        "uri": uri, "stat_exit": 0, "bytes": int(size.group(1)) if size else None}, indent=2))
    baseline, dev = data["baseline_dev"]["token_weighted_ce"], data["dev"]["token_weighted_ce"]
    baselines.append(data["baseline_dev"])
    memberships.append(member["global"]["lr"])
    inputs.append({key: data["config"][key] for key in ("model_path", "data_root", "format_root")})
    summary.append({"scope": scope, "peak_lr": peak, "train_samples": 8192, "supervised_tokens": 3407435,
        "valid_tokens": 4065213, "updates": updates, "global_batch": gb, "microbatch": mb,
        "baseline_dev_ce": baseline, "final_dev_ce": dev, "absolute_change_from_initial": dev - baseline,
        "relative_change_from_initial": dev / baseline - 1, "dev_samples": 1500, "dev_tokens": 614488,
        "gradient_norm_min": min(row["gradient_norm"] for row in records),
        "gradient_norm_max": max(row["gradient_norm"] for row in records),
        "timed_training_seconds": sum(row["complete_step_seconds"] for row in data["ranks"][0]["records"]),
        "max_rank_end_to_end_seconds": max(rank["elapsed_seconds_total"] for rank in data["ranks"]),
        "segments": data["dev"]["segments"], "checkpoint_present": True,
        "schedule_max_abs_libm_difference": max(abs(a - b) for a, b in zip(schedule, expected))})
    if beta_mode:
        summary[-1].update(beta=work["beta"], loss=beta_loss, s_ref=work["s_ref"])
assert baselines[0] == baselines[1] and memberships[0] == memberships[1] and inputs[0] == inputs[1]
selection_key = "beta" if beta_mode else "peak_lr"
selected = min(summary, key=lambda row: (row["final_dev_ce"], row[selection_key]))
verified = {"verified": True, "scope": selected["scope"], "rows": summary,
            ("selected_beta" if beta_mode else "selected_lr"): selected[selection_key],
            "selection_metric": "full dev1500 assistant-token-weighted CE, lower within scope/loss, tie lower candidate",
            "limited_short_run_only": True}
(bundle / ("verified_beta_selection.json" if beta_mode else "verified_lr_selection.json")).write_text(json.dumps(verified, indent=2))
print(json.dumps(verified, indent=2))
