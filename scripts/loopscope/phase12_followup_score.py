#!/usr/bin/env python3
"""Five-suite CPU scorer entry. Extract/seal and gold scoring are separate commands."""
import argparse
import json
from pathlib import Path

from tflt.loopscope.phase12_followup_scoring import (
    blind_seal, inspect_package, jsonl, load_inputs, score_seal, write_json,
)
from tflt.loopscope.phase12_followup_scoring_sandbox import DockerSandbox, inventory


def sandbox_checks(assets_root, *, decode_private=False):
    from tflt.loopscope.phase12_followup_scoring_logic import autologi_synthetic_cases, extract, autologi_request
    from tflt.loopscope.phase12_followup_scoring_lcb import synthetic_fixtures
    sandbox = DockerSandbox(assets_root)
    cases = []
    for case in autologi_synthetic_cases():
        decision = extract("autologi", case["row"], case["raw"])
        if decision["extraction_status"] != "ok":
            result = {"score_status": "format_failure", "correct": False, "candidate_executed": False}
            matched = case["expected_reason"] == "extraction_failed"
        else:
            result = sandbox.autologi(autologi_request(decision, case["scoring_row"]))
            matched = result.get("reason") == case["expected_reason"]
        cases.append({"benchmark": "autologi", "name": case["name"], "matches_expected": matched, "result": result})
    for request in synthetic_fixtures():
        result = sandbox.livecodebench(request)
        name = request["identity"].rsplit("/", 1)[-1]
        expected = {"stdin_pass": "passed", "functional_pass": "passed", "stdin_wrong": "wrong_answer",
                    "functional_wrong": "wrong_answer", "runtime_error": "runtime_error",
                    "syntax_error": "runtime_error", "per_case_timeout": "time_limit_exceeded", "empty_code": "format_failure"}[name]
        cases.append({"benchmark": "livecodebench", "name": name, "expected_status": expected,
                      "matches_expected": result.get("score_status") == expected, "result": result})
    private_audit = []
    if decode_private:
        for row in jsonl(Path(assets_root) / "livecodebench_scoring.jsonl"):
            result = sandbox.decode_lcb(row)
            private_audit.append({"identity": row["identity"], "result": result})
            if result.get("score_status") == "environment_unavailable":
                # A missing runtime is common to every item; never substitute
                # host decoding or repeat167 identical failed admissions.
                break
    return {"runtime_inventory": inventory(), "synthetic_cases": cases,
            "isolated_execution_verified": all(row["matches_expected"] for row in cases),
            "private_audit": private_audit,
            "all167_private_schemas_verified": len(private_audit) == 167 and
                all(row["result"].get("schema_valid") is True for row in private_audit)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--package-root", required=True)
    inspect.add_argument("--overlay-root", required=True)
    inspect.add_argument("--output", required=True)
    runtime = sub.add_parser("sandbox-check")
    runtime.add_argument("--scoring-root", required=True)
    runtime.add_argument("--decode-private", action="store_true")
    runtime.add_argument("--output", required=True)
    for name in ("extract", "score"):
        child = sub.add_parser(name)
        source = child.add_mutually_exclusive_group(required=True)
        source.add_argument("--inference-root")
        source.add_argument("--synthetic-inputs", help="artificial JSONL only")
        child.add_argument("--overlay-root")
        child.add_argument("--output-dir", required=True)
        if name == "extract":
            child.add_argument("--schedule", required=True, help="explicit JSON list of planned identity/cell/rollout")
            child.add_argument("--raw", required=True)
        else:
            child.add_argument("--seal", required=True)
            gold = child.add_mutually_exclusive_group(required=True)
            gold.add_argument("--scoring-root")
            gold.add_argument("--synthetic-targets")
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect_package(args.package_root, args.overlay_root)
        write_json(args.output, result)
    elif args.command == "sandbox-check":
        result = sandbox_checks(args.scoring_root, decode_private=args.decode_private)
        write_json(args.output, result)
    else:
        synthetic = args.synthetic_inputs is not None
        if not synthetic and not args.overlay_root:
            parser.error("formal scoring consumes the prepared SuperGPQA five-shot overlay; --overlay-root is required")
        inputs = list(jsonl(args.synthetic_inputs)) if synthetic else load_inputs(args.inference_root, args.overlay_root)
        if args.command == "extract":
            expected = json.loads(Path(args.schedule).read_text())
            result = blind_seal(inputs, expected, jsonl(args.raw), args.output_dir, synthetic=synthetic)
        else:
            targets = list(jsonl(args.synthetic_targets)) if args.synthetic_targets else None
            sandbox = DockerSandbox(args.scoring_root or Path(args.synthetic_targets).parent)
            result = score_seal(inputs, args.scoring_root, args.seal, args.output_dir, sandbox, synthetic_targets=targets)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "sandbox-check" and (not result["isolated_execution_verified"] or
                                           (args.decode_private and not result["all167_private_schemas_verified"])):
        return 3  # An unverified runtime is an explicit incomplete check.
    if args.command == "score" and not result["complete"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
