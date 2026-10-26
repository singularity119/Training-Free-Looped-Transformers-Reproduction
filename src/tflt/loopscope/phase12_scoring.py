"""Frozen Phase 12 explicit-final extraction and separate CPU scoring.

Extraction uses only the completion and the public answer domain. Mathematical
equivalence is deliberately a later operation, in a bounded CPU subprocess.
"""
from __future__ import annotations

import importlib.metadata
import multiprocessing as mp
import re
import time
from typing import Optional

from .phase12_data import choice_identity, native_payload

MATH_VERSIONS = {
    "math-verify": "0.9.0", "latex2sympy2_extended": "1.11.0",
    "antlr4-python3-runtime": "4.13.2", "sympy": "1.14.0", "mpmath": "1.3.0",
}


class GoldParseError(ValueError):
    """A source answer cannot be parsed by the frozen scorer; never drop it."""


def last_boxed_only_string(string: str) -> Optional[str]:
    # Verbatim function body: lm-eval v0.4.9.1, minerva_math/utils.py,
    # revision d021bf846218f1bb3bdc0603864789329476d464 (MIT).
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]
    return retval


def _result(status, kind=None, value=None, **extra):
    return {"extraction_status": status, "kind": kind, "value": value, **extra}


def _typed_payload(row, payload):
    spec = row["answer_spec"]
    if spec["kind"] == "native_choice":
        parsed = choice_identity(payload, spec["options"])
    elif spec["kind"] == "signed_integer":
        value = payload.strip()
        value = value[:-1].rstrip() if value.endswith(".") else value
        parsed = ({"status": "ok", "value": str(int(value))}
                  if re.fullmatch(r"[+-]?\d+", value)
                  else {"status": "invalid_answer", "value": None})
    else:
        parsed = native_payload(payload, spec)
    return _result(parsed["status"], parsed.get("kind", spec["kind"]), parsed.get("value"))


def extract(row, raw):
    """Return a JSON-safe typed answer without receiving gold or prior scores."""
    if not isinstance(raw, str):
        raise TypeError("completion must be text")
    if row["benchmark"] == "math500":
        boxed = last_boxed_only_string(raw)
        if boxed is None:
            return _result("no_final_box")
        if not boxed.startswith("\\boxed{") or not boxed.endswith("}"):
            return _result("invalid_final_box")
        return _result("ok", "boxed_math", boxed)
    if row["benchmark"] == "logiqa2":
        # The prescribed format is a complete standalone line. No BBH markers.
        payloads = re.findall(r"^Answer:([^\n]*)$", raw, re.MULTILINE)
        parsed = []
        for payload in payloads:
            match = re.fullmatch(r"\s*\(([A-D])\)\s*", payload)
            parsed.append(_result("ok", "option", match[1]) if match else _result("invalid_answer"))
    elif row["benchmark"] == "bbh":
        payloads = re.findall(
            r"(?:^(?:Final answer:|Answer:)[ \t]*|(?<!\S)So the answer is[ \t]+)"
            r"([^\n]*?)(?=[ \t]+So the answer is[ \t]+|[ \t]*$)",
            raw, re.MULTILINE,
        )
        parsed = [_typed_payload(row, payload) for payload in payloads]
    else:
        raise ValueError("unsupported benchmark: " + str(row["benchmark"]))
    if not parsed:
        return _result("no_explicit_final", final_payloads=[])
    # Compare canonical typed identities, so `(A)` and `(A).` agree.
    identities = {(p["extraction_status"], p["kind"], p["value"]) for p in parsed}
    if len(identities) > 1:
        return _result("ambiguous_final", final_payloads=payloads)
    return {**parsed[-1], "final_payloads": payloads}


extract_answer = extract


def math_versions():
    actual = {name: importlib.metadata.version(name) for name in MATH_VERSIONS}
    if actual != MATH_VERSIONS:
        raise RuntimeError("frozen MATH scoring dependencies differ: " + repr(actual))
    return actual


def _math_worker(connection, gold_text, final_box):
    try:
        math_versions()
        from math_verify import parse, verify, LatexExtractionConfig
        from math_verify.errors import TimeoutException
        from latex2sympy2_extended import NormalizationConfig

        config = LatexExtractionConfig(
            try_extract_without_anchor=True, boxed_match_priority=0,
            normalization_config=NormalizationConfig(
                basic_latex=True, units=True, malformed_operators=True,
                nits=True, boxed="last", equations=False,
            ),
        )
        options = dict(extraction_config=[config], fallback_mode="no_fallback",
                       extraction_mode="first_match", parsing_timeout=5, raise_on_error=True)
        try:
            gold = parse("$" + gold_text + "$", **options)
        except TimeoutException:
            connection.send({"verification_status": "GOLD_LIBRARY_TIMEOUT", "gold_error": True})
            return
        except Exception as exc:
            connection.send({"verification_status": "GOLD_PARSE_ERROR", "gold_error": True,
                             "error_type": type(exc).__name__})
            return
        if not gold or len(gold) != 1:
            connection.send({"verification_status": "GOLD_PARSE_ERROR", "gold_error": True})
            return
        if final_box is None:
            connection.send({"correct": False, "verification_status": "NOT_SCORED_EXTRACTION_FAILURE"})
            return
        try:
            pred = parse(final_box, **options)
            if not pred:
                result = {"correct": False, "verification_status": "PRED_PARSE_ERROR"}
            elif len(pred) != 1:
                result = {"correct": False, "verification_status": "AMBIGUOUS_EXTRACTION"}
            else:
                correct = verify(gold, pred, float_rounding=6, numeric_precision=15,
                                 strict=True, allow_set_relation_comp=False,
                                 timeout_seconds=5, raise_on_error=True)
                result = {"correct": bool(correct), "verification_status": "PARSED"}
        except TimeoutException:
            result = {"correct": False, "verification_status": "LIBRARY_TIMEOUT"}
        except Exception as exc:
            result = {"correct": False, "verification_status": "LIBRARY_ERROR",
                      "error_type": type(exc).__name__}
        connection.send(result)
    except Exception as exc:
        connection.send({"verification_status": "ENVIRONMENT_ERROR", "environment_error": True,
                         "error_type": type(exc).__name__})
    finally:
        connection.close()


def _bounded_math(gold_text, final_box, *, timeout=15, worker=_math_worker):
    """Spawn a main-thread scorer; explicit timeout override is for CPU tests only."""
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(sender, gold_text, final_box))
    deadline = time.monotonic() + timeout
    process.start()
    sender.close()
    process.join(max(0, deadline - time.monotonic()))
    if process.is_alive():
        process.terminate()
        process.join()
        result = {"correct": False, "verification_status": "OUTER_TIMEOUT"}
    elif receiver.poll():
        try:
            result = receiver.recv()
        except EOFError:
            result = {"correct": False, "verification_status": "WORKER_ERROR",
                      "worker_exitcode": process.exitcode}
    else:
        result = {"correct": False, "verification_status": "WORKER_ERROR",
                  "worker_exitcode": process.exitcode}
    receiver.close()
    process.close()
    if result.pop("gold_error", False):
        raise GoldParseError(result["verification_status"])
    if result.pop("environment_error", False):
        raise RuntimeError("MATH scorer environment failure: " + repr(result))
    return result


def score(extraction, target, row):
    """Associate one frozen blind extraction with one native source answer."""
    status = extraction["extraction_status"]
    base = {"extraction_status": status, "correct": False}
    if row["benchmark"] == "math500":
        return {**base, **_bounded_math(str(target), extraction["value"] if status == "ok" else None)}
    if row["benchmark"] == "logiqa2":
        if target not in "ABCD" or len(target) != 1:
            raise GoldParseError("invalid LogiQA source target")
        gold = _result("ok", "option", target)
    else:
        gold = _typed_payload(row, target)
        if gold["extraction_status"] == "ambiguous_option_text":
            return {**base, "verification_status": "source_target_ambiguous"}
        if gold["extraction_status"] != "ok":
            raise GoldParseError("invalid BBH source target: " + gold["extraction_status"])
    if status != "ok":
        return {**base, "verification_status": "NOT_SCORED_EXTRACTION_FAILURE"}
    return {**base, "verification_status": "COMPARED",
            "correct": (extraction["kind"], extraction["value"]) == (gold["kind"], gold["value"])}
