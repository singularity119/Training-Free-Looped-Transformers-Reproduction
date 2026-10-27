"""LiveCodeBench blind extraction and opaque requests; safe to import on host.

Private payload deserialization and candidate execution belong exclusively to
phase12_followup_scoring_lcb_runner inside the externally enforced sandbox.
"""
from __future__ import annotations

import copy

RULE_VERSION = "phase12-followup-livecodebench-official-generic-chat-v1"
RUNNER_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
REQUEST_SCHEMA = "loopscope.phase12.followup.livecodebench.request.v1"
PER_CASE_SECONDS = 6
IMAGE_PROPOSAL = "python:3.11.14-slim-bookworm"
RUNTIME_PROPOSAL_STATUS = "UNPULLED_UNVERIFIED_NOT_EXECUTED"
ISOLATION_MARKER = "PHASE12_SCORING_ISOLATED"


def extract(row, raw):
    """Exact author's Generic Chat branch, without repairing extracted code."""
    if not isinstance(raw, str):
        raise TypeError("raw completion must be a string")
    outputlines = raw.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    code = "" if len(indexlines) < 2 else "\n".join(outputlines[indexlines[-2] + 1:indexlines[-1]])
    return {"status": "ok" if code.strip() else "empty_code", "code": code,
            "rule_version": RULE_VERSION, "official_runner_revision": RUNNER_REVISION}


def prepare_request(decision, scoring_row):
    """Copy the single scoring row opaquely; never decode pickle on the host."""
    if decision.get("status") not in {"ok", "empty_code"} or not isinstance(decision.get("code"), str):
        raise ValueError("invalid frozen LiveCodeBench extraction")
    if decision.get("rule_version") != RULE_VERSION:
        raise ValueError("LiveCodeBench extraction rule version differs")
    if not isinstance(scoring_row.get("identity"), str):
        raise ValueError("LiveCodeBench scoring identity missing")
    if not isinstance(scoring_row.get("public_test_cases"), list):
        raise ValueError("LiveCodeBench public schema differs")
    if not isinstance(scoring_row.get("private_test_cases"), str):
        raise ValueError("LiveCodeBench private payload must remain an opaque string")
    if not isinstance(scoring_row.get("metadata"), dict):
        raise ValueError("LiveCodeBench metadata schema differs")
    revision = scoring_row.get("official_runner_revision", RUNNER_REVISION)
    if revision != RUNNER_REVISION:
        raise ValueError("LiveCodeBench author source revision differs")
    return {"schema": REQUEST_SCHEMA, "identity": scoring_row["identity"],
            "decision": copy.deepcopy(decision), "scoring_row": copy.deepcopy(scoring_row),
            "per_case_seconds": PER_CASE_SECONDS, "official_runner_revision": RUNNER_REVISION}


def synthetic_fixtures():
    """Handwritten public fixtures for isolated execution, with no real gold."""
    definitions = [
        ("stdin_pass", None, "2 3\n", "5\n", "a,b=map(int,input().split())\nprint(a+b)"),
        ("functional_pass", "sumTwo", "2\n3", "5", "class Solution:\n    def sumTwo(self,a,b):\n        return a+b"),
        ("stdin_wrong", None, "2 3\n", "5\n", "print(0)"),
        ("functional_wrong", "sumTwo", "2\n3", "5", "class Solution:\n    def sumTwo(self,a,b):\n        return 0"),
        ("runtime_error", None, "2 3\n", "5\n", "raise ValueError('synthetic runtime failure')"),
        ("syntax_error", None, "2 3\n", "5\n", "if broken syntax:"),
        ("per_case_timeout", None, "2 3\n", "5\n", "while True:\n    pass"),
        ("empty_code", None, "2 3\n", "5\n", None),
    ]
    import json
    requests = []
    for name, function, inp, out, code in definitions:
        mode = "functional" if function else "stdin"
        # Two cases exercise public-then-private joining; only synthetic values.
        row = {"identity": "synthetic-livecodebench/" + name,
               "engineering_synthetic": True, "benchmark": "livecodebench_v5",
               "public_test_cases": [{"input": inp, "output": out, "testtype": mode}],
               "private_test_cases": json.dumps([{"input": inp, "output": out, "testtype": mode}]),
               "metadata": {"func_name": function}, "official_runner_revision": RUNNER_REVISION}
        raw = "reasoning without a fenced program" if code is None else "```python\n" + code + "\n```"
        requests.append(prepare_request(extract({}, raw), row))
    return requests
