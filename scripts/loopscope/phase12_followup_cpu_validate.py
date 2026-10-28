#!/usr/bin/env python3
"""Validate two scorers only after the namespace backend proves isolation.

This trusted outer driver never imports the native runners or deserializes
private payloads. Every verifier, candidate, and private decode is delegated to
an admitted, per-request namespace sandbox. All model outputs are synthetic.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import sys
import time


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def record(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_jsonl(path):
    # Private payloads remain opaque strings in this process.
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def actual_outer_resources():
    fields = {}
    for name in ("/proc/self/cgroup", "/proc/meminfo"):
        path = Path(name)
        if path.is_file():
            text = path.read_text()
            fields[name] = text if name.endswith("cgroup") else "\n".join(text.splitlines()[:3])
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "effective_uid": os.geteuid(),
            "cpu_count_host_visible": os.cpu_count(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "world_size": os.environ.get("WORLD_SIZE"),
            "gpu_devices_present": bool(list(Path("/dev").glob("nvidia[0-9]*"))),
            "proc": fields}


def autologi_execution_observed(result):
    # The native AutoLogi runner predates candidate_executed. Its runtime
    # admission plus explicit native result reason proves it entered verification,
    # including the intentionally failing/20-second timeout fixtures.
    return (result.get("reason") in {"passed", "inputs_check_failed", "constraint_failed",
                                    "verifier_error", "execution_timeout"}
            and isinstance(result.get("runtime"), dict)
            and result["runtime"].get("effective_uid") not in (None, 0)
            and isinstance(result.get("isolation"), dict))


def run(args, output, started):
    from tflt.loopscope.phase12_followup_scoring_namespace import NamespaceSandbox
    from tflt.loopscope.phase12_followup_scoring_logic import (
        autologi_request, autologi_synthetic_cases, extract,
    )
    from tflt.loopscope.phase12_followup_scoring_lcb import synthetic_fixtures

    resources = actual_outer_resources()
    write_json(output / "outer_runtime.json", resources)
    if resources["system"] != "Linux" or resources["python"] != "3.12.14":
        raise RuntimeError("outer_linux_python_3_12_14_required")
    if resources["gpu_devices_present"] or resources["world_size"] not in (None, "1"):
        raise RuntimeError("single_node_zero_gpu_required")
    sandbox = NamespaceSandbox(args.scoring_root,
                               python_autologi=args.python_autologi,
                               python_lcb=args.python_lcb,
                               work_root=args.work / "namespace_sandboxes")
    probe = sandbox.probe()
    write_json(output / "isolation_probe.json", probe)
    diagnostics = args.work / "namespace_sandboxes"
    for name in ("autologi", "livecodebench"):
        path = diagnostics / (name + "_ldd.json")
        if path.exists():
            write_json(output / (name + "_ldd.json"), json.loads(path.read_text()))
    if probe.get("isolation_verified") is not True:
        raise RuntimeError("real_isolation_probe_not_passed")

    def deadline_check():
        # Each backend request has its own deadline and complete cleanup. Stop
        # before another request when insufficient envelope remains; never
        # interrupt a backend while it owns a live sandbox.
        if time.monotonic() - started > args.timeout_seconds - 70:
            raise RuntimeError("driver_deadline_before_next_request")

    cases = []
    with (output / "synthetic_cases.jsonl").open("x", encoding="utf-8") as handle:
        for case in autologi_synthetic_cases():
            deadline_check()
            decision = extract("autologi", case["row"], case["raw"])
            if decision["extraction_status"] != "ok":
                result = {"score_status": "format_failure", "correct": False,
                          "candidate_executed": False}
                matched = case["expected_reason"] == "extraction_failed"
                executed = False
            else:
                result = sandbox.autologi(autologi_request(decision, case["scoring_row"]))
                matched = result.get("reason") == case["expected_reason"]
                executed = autologi_execution_observed(result)
            item = {"benchmark": "autologi", "name": case["name"],
                    "identity": case["row"]["identity"],
                    "expected_reason": case["expected_reason"],
                    "matches_expected": matched,
                    "native_execution_observed": executed, "result": result}
            cases.append(item)
            record(handle, item)
        expected_lcb = {"stdin_pass": "passed", "functional_pass": "passed",
                        "stdin_wrong": "wrong_answer", "functional_wrong": "wrong_answer",
                        "runtime_error": "runtime_error", "syntax_error": "runtime_error",
                        "per_case_timeout": "time_limit_exceeded", "empty_code": "format_failure"}
        for request in synthetic_fixtures():
            deadline_check()
            result = sandbox.livecodebench(request)
            name = request["identity"].rsplit("/", 1)[-1]
            item = {"benchmark": "livecodebench", "name": name,
                    "identity": request["identity"], "expected_status": expected_lcb[name],
                    "matches_expected": result.get("score_status") == expected_lcb[name],
                    "native_execution_observed": result.get("candidate_executed") is True,
                    "result": result}
            cases.append(item)
            record(handle, item)

    expected_names = {"autologi": {case["name"] for case in autologi_synthetic_cases()},
                      "livecodebench": set(expected_lcb)}
    actual_names = {benchmark: {case["name"] for case in cases if case["benchmark"] == benchmark}
                    for benchmark in expected_names}
    fixture_count = len(cases)
    execution_count = sum(case["native_execution_observed"] for case in cases)
    fixture_complete = (fixture_count == 15 and actual_names == expected_names
                        and all(case["matches_expected"] for case in cases)
                        and execution_count == 13)
    synthetic_summary = {"fixture_n": fixture_count, "expected_fixture_n": 15,
                         "native_execution_n": execution_count, "expected_native_execution_n": 13,
                         "all_expected_matched": all(case["matches_expected"] for case in cases),
                         "complete": fixture_complete}
    write_json(output / "synthetic_summary.json", synthetic_summary)
    if not fixture_complete:
        raise RuntimeError("synthetic_execution_contract_not_verified")

    audits = []
    seen = set()
    with (output / "private_schema.jsonl").open("x", encoding="utf-8") as handle:
        for row in read_jsonl(args.scoring_root / "livecodebench_scoring.jsonl"):
            deadline_check()
            identity = row["identity"]
            if identity in seen:
                raise RuntimeError("duplicate_lcb_private_identity")
            seen.add(identity)
            result = sandbox.decode_lcb(row)
            item = {"identity": identity, "result": result}
            audits.append(item)
            record(handle, item)
            if result.get("score_status") == "environment_unavailable":
                # One shared admission failure is decisive; never fall back to
                # host pickle or repeat the same failed environment 167 times.
                break
    private_complete = (len(audits) == 167 and len(seen) == 167
                        and all(item["result"].get("schema_valid") is True for item in audits))
    modes = {}
    for item in audits:
        mode = item["result"].get("mode", "unverified")
        modes[mode] = modes.get(mode, 0) + 1
    summary = {"status": "VALIDATION_COMPLETE" if private_complete else "VALIDATION_INCOMPLETE",
               "scope": "synthetic_scorer_execution_and_lcb_private_schema_only",
               "model_predictions_generated": False, "formal_model_inference_performed": False,
               "isolation_verified": True, "synthetic": synthetic_summary,
               "private_identity_n": len(audits), "expected_private_identity_n": 167,
               "all167_private_schemas_verified": private_complete,
               "public_case_n": sum(item["result"].get("public_case_n", 0) for item in audits),
               "private_case_n": sum(item["result"].get("private_case_n", 0) for item in audits),
               "total_case_n": sum(item["result"].get("total_case_n", 0) for item in audits),
               "private_modes": modes, "elapsed_seconds": time.monotonic() - started,
               "completed_at_utc": utc_now(), "exit_code": 0 if private_complete else 3}
    write_json(output / "summary.json", summary)
    if not private_complete:
        raise RuntimeError("all167_private_schemas_not_verified")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--scoring-root", required=True, type=Path)
    parser.add_argument("--python-autologi", required=True, type=Path)
    parser.add_argument("--python-lcb", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=1740)
    args = parser.parse_args()
    if args.timeout_seconds < 120:
        parser.error("timeout envelope must allow bounded validation requests")
    started = time.monotonic()
    output = args.root / "validation"
    output.mkdir(exist_ok=False)
    write_json(output / "invocation.json", {"argv": sys.argv, "started_at_utc": utc_now(),
                                            "private_deserialization_on_host": False})
    try:
        summary = run(args, output, started)
    except BaseException as error:
        # No payload or verifier text is copied into this outer error record.
        failure = {"status": "VALIDATION_FAILED", "error_type": type(error).__name__,
                   "reason": str(error), "elapsed_seconds": time.monotonic() - started,
                   "exit_code": 3, "details_root": str(output),
                   "model_predictions_generated": False, "formal_model_inference_performed": False}
        write_json(args.root / "failure.json", failure)
        print(json.dumps(failure), flush=True)
        return 3
    terminal = {"status": "VALIDATION_COMPLETE", "exit_code": 0,
                "isolation_verified": summary["isolation_verified"],
                "synthetic_fixture_n": summary["synthetic"]["fixture_n"],
                "native_execution_n": summary["synthetic"]["native_execution_n"],
                "all167_private_schemas_verified": summary["all167_private_schemas_verified"],
                "summary": str(output / "summary.json")}
    write_json(args.root / "validation_complete.json", terminal)
    print(json.dumps(terminal), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
