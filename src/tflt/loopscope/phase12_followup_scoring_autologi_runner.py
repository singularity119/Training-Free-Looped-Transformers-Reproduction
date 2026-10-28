"""AutoLogi native verifier entry point, to run ONLY inside an actual sandbox.

This module does not create a sandbox. The host backend owns no-network, no
credentials, read-only mounts, CPU/memory/pid limits and the outer 25s deadline.
Runtime checks prevent accidental direct invocation; neither the environment
marker nor those checks constitute isolation. Dataset code is executed only
after the backend enters isolation.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

AUTHOR_TIMEOUT_SECONDS = 20
RULE_VERSION = "phase12-followup-logic-v1"
REQUIRED_PYTHON = "3.12.14"


class VerifierTimeout(BaseException):
    pass


def _timeout(signum, frame):
    raise VerifierTimeout("AutoLogi author deadline exceeded")


def _runtime_admission():
    """Report actual runtime facts; the Docker backend owns real isolation."""
    namespace_marker = Path('/run/phase12-isolation.json')
    namespace_backend = os.environ.get('PHASE12_ISOLATION_BACKEND') == 'linux_namespace_v1'
    namespace_admitted = False
    if namespace_backend and namespace_marker.is_file():
        namespace_admitted = json.loads(namespace_marker.read_text()).get('backend') == 'linux_namespace_v1'
    runtime = {"python": platform.python_version(), "platform": sys.platform,
               "isolation_backend": 'linux_namespace_v1' if namespace_admitted else 'docker',
               "docker_environment_file": Path("/.dockerenv").is_file(),
               "effective_uid": os.geteuid() if hasattr(os, "geteuid") else None,
               "isolated_runner_marker": os.environ.get("PHASE12_ISOLATED_RUNNER") == "1"}
    reason = None
    if not runtime["isolated_runner_marker"]:
        reason = "sandbox_required"
    elif runtime["python"] != REQUIRED_PYTHON:
        reason = "python_version_mismatch"
    elif runtime["platform"] != "linux":
        reason = "linux_required"
    elif not runtime["docker_environment_file"] and not namespace_admitted:
        reason = "docker_container_required"
    elif runtime["effective_uid"] is None or runtime["effective_uid"] == 0:
        reason = "non_root_required"
    return runtime, reason


def run_sandbox(payload, assets_path=None):
    """Execute inside an isolated CPU container; never call on the host."""
    runtime, admission_failure = _runtime_admission()
    if admission_failure is not None:
        return {"score_status": "environment_failure", "reason": admission_failure, "completed": False,
                "correct": None, "rule_version": RULE_VERSION, "runtime": runtime,
                "required_python": REQUIRED_PYTHON}
    started = time.monotonic()
    base = {"rule_version": RULE_VERSION, "author_timeout_seconds": AUTHOR_TIMEOUT_SECONDS,
            "outer_timeout_seconds": 25, "traverse_executed": False,
            "runtime": runtime, "required_python": REQUIRED_PYTHON}
    stdout, stderr = io.StringIO(), io.StringIO()
    old_handler = signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, AUTHOR_TIMEOUT_SECONDS)
    try:
        candidate = payload["candidate"]
        verifier = payload["scoring_row"]["verifier"]
        if not isinstance(candidate, str) or not all(isinstance(verifier.get(key), str)
                for key in ("Inputs_Check_code", "Constraint_List_code")):
            raise ValueError("invalid isolated AutoLogi request")
        params = ast.literal_eval(candidate)
        namespace = {}
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compile(verifier["Inputs_Check_code"], "<Inputs_Check_code>", "exec"), namespace)
            exec(compile(verifier["Constraint_List_code"], "<Constraint_List_code>", "exec"), namespace)
            # Equivalent to the author's verify_function: short-circuit input
            # validation and then every constraint, accepting any valid solution.
            if not namespace["inputs_check"](params):
                reason, correct = "inputs_check_failed", False
            else:
                reason, correct = "passed", True
                for index, constraint in enumerate(namespace["constraint_list"]):
                    if not constraint(params):
                        reason, correct = "constraint_failed", False
                        break
            print(correct)
        # The author accepts stdout stripped exactly True/true and rejects any
        # stderr. Do not silently discard prints from a native verifier.
        if correct and (stdout.getvalue().strip() not in ("True", "true") or stderr.getvalue()):
            reason, correct = "author_stdout_mismatch", False
        return {**base, "score_status": "scored", "reason": reason, "completed": True, "correct": correct,
                "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
                "elapsed_seconds": time.monotonic() - started}
    except VerifierTimeout:
        return {**base, "score_status": "execution_timeout", "reason": "execution_timeout", "completed": False,
                "correct": None, "elapsed_seconds": time.monotonic() - started}
    except BaseException as exc:
        return {**base, "score_status": "verifier_error", "reason": "verifier_error", "completed": False,
                "correct": None, "error_type": type(exc).__name__, "error": str(exc),
                "elapsed_seconds": time.monotonic() - started}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def main():
    payload = json.load(sys.stdin)
    result = run_sandbox(payload)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
