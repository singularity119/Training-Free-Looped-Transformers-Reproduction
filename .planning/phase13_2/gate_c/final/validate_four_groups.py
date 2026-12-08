"""One-shot CPU readback of existing Gate C records; no inference or scoring."""
from datetime import datetime
import fcntl
import itertools
import json
from pathlib import Path
import time

from tflt.loopscope.phase13_2.acquisition_validation import (
    load_valid_records, summarize_coverage, validate_record,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "gate_a/data/membership_v2_logiqa256/calibration.jsonl"
ROWS = [json.loads(line) for line in SOURCE.open() if line.strip()]
MEMBERS = {row["identity"]: row for row in ROWS}
assert len(ROWS) == len(MEMBERS) == 366
groups, records, index, ledger = {}, {}, [], []
for backend, attempt in (("eager", "attempt01"), ("sdpa", "sdpa_attempt01")):
    for policy in ("native", "fused"):
        name = policy + "_" + backend
        local = ROOT / attempt / policy
        readback = local / "readback"
        paths = sorted(readback.glob("**/records/*.json"))
        values = load_valid_records(paths, ROWS, policy)
        assert len(paths) == len(values) == 366
        for identity, value in values.items():
            validate_record(value, MEMBERS[identity], policy, backend)
        records[name] = values
        for path in paths:
            value = json.loads(path.read_text())
            index.append({"group": name, "identity": value["identity"], "path": str(path),
                          "panswer_status": value["answer_anchor"]["status"]})
        status = json.loads((readback / "status.json").read_text())
        assert status["status"] == "WORKERS_COMPLETE" and status["exit_code"] == 0
        assert len(status["children"]) == 10 and all(c["exit_code"] == 0 for c in status["children"])
        visibility = json.loads((readback / "gpu_visibility.json").read_text())
        assert visibility["actual_gpu_count"] == 8
        workers = [readback / "admission"] + [readback / "workers" / str(i) for i in range(8)]
        for worker in workers:
            runtime = json.loads((worker / "runtime.json").read_text())
            assert runtime["kernel_policy"] == policy and runtime["attention"] == backend
            assert runtime["visible_gpu_count"] == 1 and "A100" in runtime["gpu"]
            assert runtime["torch"] == "2.10.0+cu128" and runtime["transformers"] == "5.3.0"
            assert runtime["dtype"] == "bfloat16" and runtime["batch_size"] == 1
            summary = json.loads((worker / "summary.json").read_text())
            assert summary["status"] == "COMPLETE" and summary["oom_count"] == 0
            loading = json.loads((worker / "loading_info.json").read_text())
            assert not any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            dispatch = json.loads((worker / "constructed_dispatch.json").read_text())
            assert len(dispatch) == 24
            if policy == "fused":
                calls = json.loads((worker / "kernel_calls.json").read_text())
                assert all(calls.get(k, 0) > 0 for k in ("causal_conv1d_fn", "causal_conv1d_update",
                    "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"))
                assert all("fla" in d["norm"] for d in dispatch)
            else:
                assert all("transformers" in d["norm"] for d in dispatch)
            if backend == "sdpa":
                observed = json.loads((worker / "attention_dispatch.json").read_text())
                assert observed["prefill_calls"] > 0 and observed["decode_calls"] > 0
        admission = json.loads((readback / "admission/admission.json").read_text())
        assert admission["status"] == "ADMISSION_COMPLETE"
        shape = admission["shape"]
        assert shape["measured_cache_tokens"] == 10105 and shape["forced_or_generated_token_count"] == 8192
        assert shape["native_replay_comparison"] == {"max_abs": 0.0, "argmax_equal": True}
        assert shape["late_projection_max_abs"] == 0 and shape["oom_count"] == 0
        sdpa = None
        if backend == "sdpa":
            sdpa = json.loads((readback / "admission/sdpa_preflight.json").read_text())
            assert "aten::_scaled_dot_product_flash_attention" in sdpa["actual_sdpa_operators"]
            assert sdpa["forced_kernel"] is None
            native = sdpa["native_generation"]
            assert all(s["max_abs"] == 0 and s["argmax_equal"] for s in native["step_checks"])
            assert native["semantic_panswer_check"]["max_abs"] == 0
        coverage = summarize_coverage({policy: values}, ROWS)["routes"][policy]
        resources = {"generated_tokens": sum(len(x["generated_ids"]) for x in values.values()),
            "max_generated_tokens": max(len(x["generated_ids"]) for x in values.values()),
            "generation_seconds": sum(x["resources"]["generation_seconds"] for x in values.values()),
            "replay_seconds": sum(x["resources"]["replay_seconds"] for x in values.values()),
            "max_peak_allocated_bytes": max(x["resources"][phase]["peak_allocated_bytes"]
                for x in values.values() for phase in ("generation_memory", "replay_memory")),
            "process_wall_seconds": status["elapsed_seconds"], "admission_seconds": admission["elapsed_seconds"],
            "oom_count": 0, "allocated_gpus": 8, "workers_per_gpu": 1}
        terminal = json.loads((local / "terminal_status.json").read_text())
        assert terminal["jobStatus"] == "COMPLETED"
        start = datetime.fromisoformat(terminal["trainingStartTime"])
        end = datetime.fromisoformat(terminal["trainingEndTime"])
        ledger.append({"group": name, "job_id": terminal["modelTrainingJobId"], "status": terminal["jobStatus"],
            "training_start": terminal["trainingStartTime"], "training_end": terminal["trainingEndTime"],
            "platform_interval_seconds": (end - start).total_seconds(), "allocated_gpus": 8,
            "platform_interval_times_requested_gpu_hours": (end - start).total_seconds() * 8 / 3600,
            "billing_or_release_guarantee": False})
        groups[name] = {"coverage": coverage, "resources": resources, "readback": str(readback),
            "long_shape": shape, "full_attention": backend, "linear_policy": policy,
            "sdpa_operators_on_bounded_preflight": None if sdpa is None else sdpa["actual_sdpa_operators"]}

names = sorted(records)
assert all(records[name][identity]["input_ids"] == records[names[0]][identity]["input_ids"]
           for identity in MEMBERS for name in names)
answer_sets = {name: {i for i, r in values.items() if r["panswer"] is not None}
               for name, values in records.items()}
common = set.intersection(*answer_sets.values())
pairwise = {a + "__" + b: sorted(answer_sets[a] & answer_sets[b]) for a, b in itertools.combinations(names, 2)}
empty_strata = {name: [(b, s) for b, strata in group["coverage"]["by_stratum"].items()
                     for s, counts in strata.items() if counts["panswer"] == 0]
                for name, group in groups.items()}
monitors = []
for attempt in ("attempt01", "sdpa_attempt01"):
    root = ROOT / attempt / "observer"
    state = json.loads((root / "watch-state.json").read_text())
    assert not state["active"] and state["stop_reason"] == "agent_acknowledged"
    lock = (root / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.close()
    monitors.append({"root": str(root), "pid": state["pid"], "active": False,
                     "lock_released": True, "outbox": state["outbox"]})
report = {"status": "FOUR_GROUP_ACQUISITION_COMPLETE", "expected_records": 1464,
    "valid_records": len(index), "shared_input_ids_equal": True, "target_gold_loaded": False,
    "groups": groups, "all_four_common_p0": sorted(MEMBERS), "all_four_common_panswer": sorted(common),
    "pairwise_common_panswer": pairwise, "empty_panswer_strata": empty_strata,
    "job_ledger": ledger, "monitors": monitors,
    "platform_interval_times_requested_gpu_hours": sum(x["platform_interval_times_requested_gpu_hours"] for x in ledger),
    "no_selector_or_outcome_computation": True, "validation_time_unix": time.time()}
out = Path(__file__).parent
with (out / "FOUR_GROUP_VALIDATION.json").open("x") as handle:
    json.dump(report, handle, ensure_ascii=False, indent=2)
with (out / "RECORD_INDEX.jsonl").open("x") as handle:
    for item in index:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
print(json.dumps({"status": report["status"], "valid_records": len(index),
    "panswer_counts": {n: len(s) for n, s in answer_sets.items()}, "all_four_common_panswer": len(common),
    "empty_panswer_strata": empty_strata, "gpu_hours_interval": report["platform_interval_times_requested_gpu_hours"]}))
