"""Frozen gold-blind extraction and native logic-benchmark score adapters.

Zebra follows ZeroEval 8c1485edf12c6efb5f69135a562927c5ad484059's
last-complete-JSON and single-output cell comparison. AutoLogi follows
d67fda13ab3d950403b32ca2242aee426e54472a's literal extraction order.
Dataset verifier programs are transported here and never executed on the host.
"""
from __future__ import annotations

import ast
import json
import re

RULE_VERSION = "phase12-followup-logic-v1"
AUTOLOGI_VERIFIER_FIELDS = ("Inputs_Check_code", "Constraint_List_code")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def last_complete_json(text):
    """Author brace-stack behavior, including its non-string-aware scanning."""
    stack, start, last = [], None, None
    for index, char in enumerate(text):
        if char == "{":
            stack.append(index)
            if start is None:
                start = index
        elif char == "}" and stack:
            stack.pop()
            if not stack:
                last, start = text[start:index + 1], None
    if last:
        try:
            return json.loads(last.replace("\n", ""))
        except json.JSONDecodeError:
            pass
    return None


def _autologi_literal(text):
    """Safe literal parsing only: fence, last dict, last list, author fallbacks."""
    blocks = re.findall(r"```(?:\s*[\w]+)?\s*\n(.*?)```", text, re.DOTALL)
    fragment = blocks[-1] if blocks else None
    source = "last_fenced_block" if blocks else None
    if fragment is None:
        stack, start, last = [], None, None
        for index, char in enumerate(text):
            if char == "{":
                if not stack:
                    start = index
                stack.append(char)
            elif char == "}" and stack:
                stack.pop()
                if not stack:
                    last = text[start:index + 1]
        lists = re.findall(r"\[.*?\]", text, re.DOTALL)
        if last is not None:
            fragment, source = last, "last_complete_dict"
        elif lists:
            fragment, source = lists[-1], "last_list_match"
    if fragment is None:
        return {"extraction_status": "extraction_failed", "kind": "python_literal", "value": None,
                "failure_reason": "no_author_candidate"}
    fragment = re.sub(r"//.*?\n", "", fragment)
    try:
        value = ast.literal_eval(fragment.replace("true", "True").replace("false", "False"))
        parser = "literal_eval_boolean_replacement"
    except (SyntaxError, ValueError, TypeError):
        try:
            if "=" in fragment:
                value = ast.literal_eval(fragment.split("=", 1)[1].strip())
                parser = "assignment_rhs_literal_eval"
            else:
                value = json.loads(fragment)
                parser = "json_fallback"
        except (SyntaxError, ValueError, TypeError, json.JSONDecodeError):
            return {"extraction_status": "extraction_failed", "kind": "python_literal", "value": None,
                    "candidate_source": source, "failure_reason": "author_literal_parse_failed"}
    # A JSON round-trip must not silently turn tuples into lists or drop set /
    # integer-key identities. The author embeds str(params) in its program.
    return {"extraction_status": "ok", "kind": "python_literal", "value": repr(value),
            "candidate_source": source, "literal_parser": parser}


def extract(benchmark, row, raw):
    """Return a sealed extraction decision without seeing any target/verifier."""
    require(benchmark in ("autologi", "zebralogic"), "unsupported logic benchmark")
    require(isinstance(raw, str), "raw completion must be text")
    require(not {"target", "gold", "verifier", "correct", "score"}.intersection(row),
            "blind extraction row contains scoring fields")
    if benchmark == "autologi":
        result = _autologi_literal(raw)
    else:
        parsed = last_complete_json(raw)
        if parsed is None:
            result = {"extraction_status": "no_complete_json", "kind": "zebra_grid", "value": None}
        elif not isinstance(parsed, dict) or not isinstance(parsed.get("solution"), dict):
            result = {"extraction_status": "missing_solution", "kind": "zebra_grid", "value": None}
        else:
            result = {"extraction_status": "ok", "kind": "zebra_grid", "value": parsed["solution"]}
    return {"rule_version": RULE_VERSION, "benchmark": benchmark, **result}


def _zebra_gold(target, row):
    require(isinstance(target, dict) and isinstance(target.get("header"), list)
            and target["header"] and target["header"][0] == "House"
            and isinstance(target.get("rows"), list) and target["rows"], "invalid native Zebra target")
    columns = target["header"][1:]
    require(columns and len(set(columns)) == len(columns) and all(isinstance(v, str) for v in columns),
            "invalid native Zebra columns")
    require(all(isinstance(values, list) and len(values) == len(columns) + 1
                and all(isinstance(v, str) and v for v in values) for values in target["rows"]),
            "invalid native Zebra target cells")
    spec = row.get("answer_spec", {})
    require(spec.get("kind") == "zebra_grid" and spec.get("columns") == columns
            and spec.get("houses") == len(target["rows"]), "native Zebra target/input shape differs")
    return columns, target["rows"]


def score_zebra(decision, target, row):
    """Full-grid primary, cell accuracy auxiliary; native House/column mapping."""
    columns, truth_rows = _zebra_gold(target, row)
    total = len(columns) * len(truth_rows)
    result = {"rule_version": RULE_VERSION, "score_status": "scored", "completed": True,
              "correct": False, "correct_cells": 0, "total_cells": total, "cell_accuracy": 0.0,
              "reason": decision.get("extraction_status"), "missing_cells": 0, "malformed_cells": 0}
    if decision.get("extraction_status") != "ok":
        return result
    prediction = decision.get("value")
    require(isinstance(prediction, dict), "saved Zebra extraction is not a solution table")
    correct, missing, malformed = 0, 0, 0
    for index, truth in enumerate(truth_rows):
        house = prediction.get(f"House {index + 1}")
        if house is not None and not isinstance(house, dict):
            malformed += len(columns)
            continue
        for column_index, column in enumerate(columns, 1):
            if house is None or column not in house:
                missing += 1
                continue
            value = house[column]
            if value is None or value == "" or value == []:
                missing += 1
                continue
            if isinstance(value, list):
                value = value[0]  # Author uses the first list entry, never best-of.
            if not isinstance(value, str):
                malformed += 1
                continue
            if value.lower().strip() == truth[column_index].lower().strip():
                correct += 1
    reason = "passed" if correct == total else "malformed_cell" if malformed else "missing_cell" if missing else "cell_mismatch"
    return {**result, "correct": correct == total, "correct_cells": correct, "cell_accuracy": correct / total,
            "missing_cells": missing, "malformed_cells": malformed, "reason": reason}


def autologi_request(decision, scoring_row):
    """Project only the two verifier programs needed by the isolated runner."""
    require(decision.get("extraction_status") == "ok" and decision.get("kind") == "python_literal"
            and isinstance(decision.get("value"), str), "AutoLogi candidate was not extracted")
    verifier = scoring_row.get("verifier")
    require(isinstance(verifier, dict) and all(isinstance(verifier.get(name), str)
                                             for name in AUTOLOGI_VERIFIER_FIELDS), "native AutoLogi verifier fields missing")
    return {"candidate": decision["value"], "scoring_row": {
        "identity": scoring_row.get("identity"),
        "verifier": {name: verifier[name] for name in AUTOLOGI_VERIFIER_FIELDS}}}


def autologi_synthetic_cases():
    """Only program strings here; execute these fixtures inside the CPU sandbox."""
    check = "def inputs_check(inputs):\n    return isinstance(inputs, list) and len(inputs) == 2 and set(inputs) == {'red', 'blue'}\n"
    constraints = "constraint_list = [lambda inputs: inputs[0] != inputs[1], lambda inputs: 'red' in inputs]\n"
    cases = [
        ("valid_solution_one", "['red', 'blue']", check, constraints, "passed"),
        ("valid_solution_two", "['blue', 'red']", check, constraints, "passed"),
        ("input_check_failed", "['red', 'red']", check, constraints, "inputs_check_failed"),
        ("constraint_failed", "['red', 'blue']", check,
         "constraint_list = [lambda inputs: inputs[0] == 'blue']\n", "constraint_failed"),
        ("verifier_error", "['red', 'blue']", check,
         "def bad(inputs):\n    raise RuntimeError('synthetic verifier failure')\nconstraint_list = [bad]\n", "verifier_error"),
        ("execution_timeout", "['red', 'blue']",
         "def inputs_check(inputs):\n    while True:\n        pass\n", constraints, "execution_timeout"),
        ("extraction_failed", "I cannot produce an arrangement.", check, constraints, "extraction_failed"),
    ]
    return [{"name": name, "raw": raw, "expected_reason": expected,
             "row": {"identity": "synthetic/autologi/" + name, "benchmark": "autologi"},
             "scoring_row": {"identity": "synthetic/autologi/" + name, "verifier": {
                 "Inputs_Check_code": inputs, "Constraint_List_code": rules,
                 "Traverse_code": "raise AssertionError('Traverse must never execute')"}}}
            for name, raw, inputs, rules, expected in cases]
