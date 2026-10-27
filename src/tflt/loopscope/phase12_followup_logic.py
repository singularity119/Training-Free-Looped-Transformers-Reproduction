"""Pure-CPU source projection and synthetic-only parser checks for logic suites.

Dataset-supplied AutoLogi verifier programs are transported, never executed here.
ZebraLogic prompt structure is taken from the author's public blank-grid source.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dump_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def duplicate_groups(records, normalize=False):
    grouped = defaultdict(list)
    for row in records:
        value = row["problem"]
        grouped[normalized(value) if normalize else value].append(row["identity"])
    return [ids for ids in grouped.values() if len(ids) > 1]


def validate_pair(inputs, scoring):
    identities = [row["identity"] for row in inputs]
    require(len(identities) == len(set(identities)), "native identity collision")
    require(identities == [row["identity"] for row in scoring], "scoring membership/order mismatch")
    private = {"code", "target", "answer", "solution", "gold", "solution_space_size", "domain_size"}
    require(not any(private.intersection(row) for row in inputs), "private field in inference input")
    return {"n": len(inputs), "unique_identity": True, "scoring_membership_order_equal": True,
            "private_top_level_fields_absent": True,
            "duplicates_exact": duplicate_groups(inputs),
            "duplicates_nfkc_whitespace": duplicate_groups(inputs, normalize=True)}


def autologi_records(native_rows, language_key, hf_rows=None):
    """Keep the author's exact prompt; source ``lang`` is retained even if wrong."""
    language = {"en": "en", "cn": "zh"}[language_key]
    if hf_rows is not None:
        require(len(native_rows) == len(hf_rows), "author releases have different membership")
        require(all(a["prompt"] == b["prompt"] and a["code"] == b["code"]
                    for a, b in zip(native_rows, hf_rows)), "author prompt/verifier versions differ")
    inputs, scoring, examples = [], [], []
    for index, row in enumerate(native_rows):
        identity = f"autologi/{language_key}/{row['idx']}"
        inputs.append({"identity": identity, "benchmark": "autologi", "task": f"autologi_{language_key}",
                       "source_id": row["idx"], "source_index": index, "split": "test",
                       "language": language, "lang": row["lang"], "normalized_language": language,
                       "problem": row["prompt"], "user_message": row["prompt"],
                       "answer_spec": {"kind": "program_verified_arrangement",
                                       "format_description": row["input_format"]}})
        item = {"identity": identity, "verifier": row["code"], "source_lang": row["lang"],
                "group_id": row["group_id"], "question": row["question"],
                "logi_constraints": row["logi_constraints"]}
        if hf_rows is not None:
            item["author_hf_metadata"] = {k: v for k, v in hf_rows[index].items()
                                          if k not in {"prompt", "question", "logi_constraints",
                                                       "input_format", "example", "code", "lang"}}
        scoring.append(item)
        examples.append({"identity": identity, "kind": "native_format_example_not_gold",
                         "example_text": row["example"], "already_in_user_message": True})
    return inputs, scoring, examples


def literal_constant(path, name):
    """Read a reviewed upstream template string without importing its module."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name
                                               for target in node.targets):
            value = ast.literal_eval(node.value)
            require(isinstance(value, str), "template is not a literal string")
            return value
    raise ValueError("upstream template constant missing: " + name)


def zebra_grid_records(public_rows, solution_rows, template):
    require(len(public_rows) == len(solution_rows), "public/gold grid count differs")
    inputs, scoring = [], []
    for index, (public, sealed) in enumerate(zip(public_rows, solution_rows)):
        require(public["id"] == sealed["id"] and public["puzzle"] == sealed["puzzle"],
                "public/gold puzzle identity differs")
        columns = public["solution"]["header"]
        house_count = len(public["solution"]["rows"])
        require(columns[0] == "House", "native grid first column must be House")
        require(all(cell == "___" for row in public["solution"]["rows"] for cell in row),
                "prompt structure must come from public blank grid, never solution values")
        gold = sealed["solution"]
        require(gold["header"] == columns and len(gold["rows"]) == house_count,
                "gold/public grid shapes differ")
        require(all(len(row) == len(columns) and all(isinstance(cell, str) and cell and cell != "___"
                                                     for cell in row) for row in gold["rows"]),
                "gold grid has missing or placeholder cells")
        output_template = {"reasoning": "___", "solution": {
            f"House {i+1}": {name: "___" for name in columns[1:]} for i in range(house_count)}}
        prompt = template.replace("{puzzle}", public["puzzle"]).replace(
            "{json_template}", json.dumps(output_template, indent=4))
        identity = "zebralogic/grid_mode/" + public["id"]
        inputs.append({"identity": identity, "benchmark": "zebralogic", "task": "grid_mode",
                       "source_id": public["id"], "source_index": index, "split": "test", "language": "en",
                       "problem": public["puzzle"], "user_message": prompt,
                       "answer_spec": {"kind": "zebra_grid", "columns": columns[1:],
                                       "houses": house_count}, "size": public["size"]})
        scoring.append({"identity": identity, "target": sealed["solution"],
                        "size": sealed["size"], "created_at": sealed["created_at"]})
    return inputs, scoring


def zebra_mc_records(public_rows, solution_rows, template):
    """Auxiliary MC representation; never pooled with the 1000 grid puzzles."""
    require(len(public_rows) == len(solution_rows), "public/gold MC count differs")
    inputs, scoring = [], []
    for index, (public, sealed) in enumerate(zip(public_rows, solution_rows)):
        require(all(public[k] == sealed[k] for k in ["id", "puzzle", "question", "choices"]),
                "public/gold MC membership differs")
        choices = public["choices"]
        choice_string = "".join(f"- ({chr(65+i)}) {text}\n" for i, text in enumerate(choices))
        problem = public["puzzle"] + "\n\n" + public["question"]
        prompt = template.replace("{question}", problem).replace("{choices}", choice_string)
        identity = "zebralogic/mc_mode/" + public["id"]
        inputs.append({"identity": identity, "benchmark": "zebralogic_mc_auxiliary", "task": "mc_mode",
                       "source_id": public["id"], "source_index": index, "split": "test", "language": "en",
                       "problem": problem, "user_message": prompt, "choices": choices,
                       "answer_spec": {"kind": "json_choice", "labels": [chr(65+i) for i in range(len(choices))]}})
        scoring.append({"identity": identity, "target": sealed["answer"]})
    return inputs, scoring


def extract_last_complete_json(text):
    """Author ZeroEval brace-stack parser, retained for synthetic contract tests."""
    stack, start, last = [], None, None
    for index, character in enumerate(text):
        if character == "{":
            stack.append(index)
            if start is None:
                start = index
        elif character == "}" and stack:
            stack.pop()
            if not stack:
                last, start = text[start:index+1], None
    if last:
        try:
            return json.loads(last.replace("\n", ""))
        except json.JSONDecodeError:
            pass
    return None


def parse_autologi_arrangement(text):
    """Author extraction order, using only safe literal parsing, never exec."""
    code = re.findall(r"```(?:\s*[\w]+)?\s*\n(.*?)```", text, re.DOTALL)
    candidate = code[-1] if code else None
    if candidate is None:
        stack, start, last = [], None, None
        for index, character in enumerate(text):
            if character == "{":
                if not stack:
                    start = index
                stack.append(character)
            elif character == "}" and stack:
                stack.pop()
                if not stack:
                    last = text[start:index+1]
        lists = re.findall(r"\[.*?\]", text, re.DOTALL)
        candidate = last if last is not None else lists[-1] if lists else None
    if candidate is None:
        return {"status": "extraction_failed", "value": None}
    candidate = re.sub(r"//.*?\n", "", candidate)
    try:
        value = ast.literal_eval(candidate.replace("true", "True").replace("false", "False"))
    except (SyntaxError, ValueError, TypeError):
        try:
            value = ast.literal_eval(candidate.split("=", 1)[1].strip()) if "=" in candidate else json.loads(candidate)
        except (SyntaxError, ValueError, TypeError, json.JSONDecodeError):
            return {"status": "extraction_failed", "value": None}
    return {"status": "parsed", "value": value}


def zebra_grid_synthetic_score(parsed, gold):
    """Reviewable author cell comparison on synthetic data only in this Gate."""
    total = len(gold["rows"]) * (len(gold["header"]) - 1)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("solution"), dict):
        return {"status": "no_solution", "correct_cells": 0, "total_cells": total, "solved": False}
    correct = 0
    for i, row in enumerate(gold["rows"]):
        for j, column in enumerate(gold["header"][1:], start=1):
            predicted = parsed["solution"].get(f"House {i+1}", {}).get(column)
            if isinstance(predicted, list):
                predicted = predicted[0] if predicted else None
            if isinstance(predicted, str) and predicted and predicted.lower().strip() == row[j].lower().strip():
                correct += 1
    return {"status": "parsed", "correct_cells": correct, "total_cells": total, "solved": correct == total}
