"""LiveCodeBench adapter: run ONLY inside an externally restricted container.

The container must enforce nonroot, no network, read-only source/runtime, no
credentials, bounded tmpfs, CPU/memory/pids and a host wall deadline. This module
is not itself a sandbox. In particular, the author's reliability_guard is not
an isolation boundary. Never import this module to decode private data on host.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import platform
import sys
import time
import zlib

REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
REQUEST_SCHEMA = "loopscope.phase12.followup.livecodebench.request.v1"


def require_isolation():
    # This tripwire prevents accidental native invocation. The caller must still
    # provide and verify the actual container restrictions documented above.
    namespace_marker = Path('/run/phase12-isolation.json')
    namespace_admitted = (os.environ.get('PHASE12_ISOLATION_BACKEND') == 'linux_namespace_v1'
                          and namespace_marker.is_file()
                          and json.loads(namespace_marker.read_text()).get('backend') == 'linux_namespace_v1')
    if (platform.system() != "Linux" or (not Path("/.dockerenv").is_file() and not namespace_admitted) or os.geteuid() == 0
            or os.environ.get("PHASE12_SCORING_ISOLATED") != "1"):
        raise RuntimeError("isolated_nonroot_container_required")


def runtime_info():
    python = platform.python_version()
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "tqdm")}
    if sys.version_info[:3] != (3, 11, 14) or versions != {"numpy": "2.2.5", "tqdm": "4.67.1"}:
        raise RuntimeError("pinned_runtime_version_mismatch")
    return {"python": python, **versions, "official_runner_revision": REVISION,
            "actual_isolation_enforced_by_caller": True, "runtime_measured_inside_container": True}


def decoded_sample(row):
    """Mirror author's JSON then base64/zlib/pickle fallback inside isolation."""
    public = row["public_test_cases"]
    if isinstance(public, str):
        public = json.loads(public)
    private_string = row["private_test_cases"]
    try:
        private = json.loads(private_string)
    except Exception:
        private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(private_string.encode("utf-8")))))
    metadata = row["metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    if not isinstance(public, list) or not isinstance(private, list) or not isinstance(metadata, dict):
        raise ValueError("payload_schema_error")
    cases = public + private
    if not cases:
        raise ValueError("empty_test_population")
    function = metadata.get("func_name", None)
    if function is not None and (not isinstance(function, str) or not function):
        raise ValueError("functional_name_schema_error")
    mode = "functional" if function is not None else "stdin"
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"input", "output", "testtype"}:
            raise ValueError("case_schema_error")
        if not isinstance(case["input"], str) or not isinstance(case["output"], str) or case["testtype"] != mode:
            raise ValueError("case_type_error")
        if mode == "functional":
            # The author parses each argument line and one JSON expected value.
            [json.loads(line) for line in case["input"].split("\n")]
            json.loads(case["output"])
    sample = {"input_output": json.dumps({"inputs": [case["input"] for case in cases],
               "outputs": [case["output"] for case in cases], "fn_name": function})}
    audit = {"public_case_n": len(public), "private_case_n": len(private), "total_case_n": len(cases),
             "mode": mode, "schema_valid": True, "test_order": "public_then_private",
             "per_case_seconds": 6, "official_outer_candidate_seconds": 7 * len(cases) + 5}
    return sample, audit


def decode_audit(row):
    try:
        _, audit = decoded_sample(row)
        return {"identity": row["identity"], "status": "schema_valid", **audit}
    except Exception as error:
        # Exception text can contain tests; retain only a type and fixed reason.
        return {"identity": row.get("identity"), "status": "scoring_environment_failure",
                "failure_class": "payload_decode_or_schema_error", "exception_type": type(error).__name__,
                "schema_valid": False}


def execute(payload, scorer_assets):
    identity = payload.get("identity")
    if payload.get("schema") != REQUEST_SCHEMA or payload.get("per_case_seconds") != 6 or payload.get("official_runner_revision") != REVISION:
        raise ValueError("request_contract_mismatch")
    decision = payload["decision"]
    if decision.get("status") == "empty_code":
        return {"identity": identity, "status": "format_failure", "correct": False,
                "valid_scoring": True, "failure_class": "empty_code", "candidate_executed": False,
                "execution_complete": True, "score_status": "format_failure"}
    if decision.get("status") != "ok" or not isinstance(decision.get("code"), str) or not decision["code"].strip():
        raise ValueError("invalid_extraction_decision")
    row = payload["scoring_row"]
    if row["identity"] != identity:
        raise ValueError("request_identity_mismatch")
    sample, audit = decoded_sample(row)
    sys.path.insert(0, str(Path(scorer_assets).resolve()))
    from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
    start = time.monotonic()
    # Author errors may print input/expected or code. They stay inside the
    # sandbox; only scalar result codes leave through this adapter's JSON.
    try:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            result, metadata = check_correctness(sample, decision["code"], timeout=6, debug=False)
    except Exception as error:
        elapsed = time.monotonic() - start
        global_timeout = elapsed >= audit["official_outer_candidate_seconds"] - .5
        return {"identity": identity, "status": "global_timeout" if global_timeout else "runner_error",
                "correct": False if global_timeout else None, "valid_scoring": global_timeout,
                "execution_complete": global_timeout, "score_status": "global_timeout" if global_timeout else "runner_error",
                "failure_class": "official_global_timeout_metadata_error" if global_timeout else "official_runner_error",
                "official_error_code": -5, "global_timeout_fallback_code": -1 if global_timeout else None,
                "exception_type": type(error).__name__, "candidate_executed": True,
                "elapsed_seconds": elapsed, **audit}
    elapsed = time.monotonic() - start
    result = [value.item() if hasattr(value, "item") else value for value in result]
    code = metadata.get("error_code")
    complete_pass = len(result) == audit["total_case_n"] and all(value > 0 for value in result)
    classes = {-2: "wrong_answer", -3: "time_limit_exceeded", -4: "runtime_error", -5: "runner_error", -1: "global_timeout"}
    if complete_pass:
        status = "passed"
    elif code in classes:
        status = classes[code]
    elif any(value == -1 for value in result):
        status = "global_timeout"
    elif any(value <= 0 for value in result):
        status = "wrong_answer"
    else:
        status = "runner_error"
    environment_failure = status == "runner_error"
    return {"identity": identity, "status": status, "correct": None if environment_failure else complete_pass,
            "valid_scoring": not environment_failure, "official_error_code": code,
            "score_status": status, "execution_complete": not environment_failure,
            "case_results": result, "candidate_executed": True, "elapsed_seconds": elapsed,
            "author_execution_seconds": metadata.get("execution time"), **audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-assets", default="/scorer_assets")
    parser.add_argument("--decode-only", action="store_true", help="stdin JSONL scoring rows; outputs counts/schema only")
    args = parser.parse_args()
    try:
        require_isolation()
        runtime = runtime_info()
    except Exception as error:
        print(json.dumps({"status": "scoring_environment_failure", "score_status": "scoring_environment_failure",
                          "correct": None, "valid_scoring": False, "execution_complete": False,
                          "failure_class": "isolation_or_pinned_runtime_unavailable", "exception_type": type(error).__name__}))
        return
    if args.decode_only:
        for line in sys.stdin:
            if line.strip():
                print(json.dumps({**decode_audit(json.loads(line)), "runtime": runtime}), flush=True)
    else:
        try:
            result = execute(json.load(sys.stdin), args.scorer_assets)
        except Exception as error:
            result = {"status": "scoring_environment_failure", "correct": None, "valid_scoring": False,
                      "failure_class": "request_decode_import_or_runtime_error", "exception_type": type(error).__name__,
                      "score_status": "scoring_environment_failure", "execution_complete": False}
        print(json.dumps({**result, "runtime": runtime}), flush=True)


if __name__ == "__main__":
    main()
