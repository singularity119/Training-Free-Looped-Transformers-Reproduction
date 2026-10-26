"""CPU-only preparation of the three complete Phase 12 public text benchmarks.

Native records and order are retained. Gold never enters inference records.
This module renders user messages; Gate B owns tokenizer/chat-template binding.
"""
from __future__ import annotations

import json
import html
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

SCHEMA = "loopscope.phase12.inputs.v1"
LOGIQA_INSTRUCTION = (
    "Reason step by step, then end your response with exactly one line in the form "
    "Answer: (X), where X is A, B, C, or D."
)
MATH_INSTRUCTION = (
    "Solve the following problem step by step. End your response with the final "
    "mathematical answer enclosed in \\boxed{...}."
)
MCQ_TASKS = {
    "date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
    "logical_deduction_five_objects", "logical_deduction_seven_objects",
    "logical_deduction_three_objects", "movie_recommendation", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection",
    "snarks", "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects",
}
NATIVE_SPECS = {
    "boolean_expressions": {"kind": "literal", "values": ["False", "True"]},
    "causal_judgement": {"kind": "literal", "values": ["No", "Yes"]},
    "dyck_languages": {"kind": "bracket_sequence", "alphabet": ")]}>", "order_matters": True},
    "formal_fallacies": {"kind": "literal", "values": ["invalid", "valid"]},
    "multistep_arithmetic_two": {"kind": "signed_integer"},
    "navigate": {"kind": "literal", "values": ["No", "Yes"]},
    "object_counting": {"kind": "nonnegative_integer"},
    "sports_understanding": {"kind": "literal", "values": ["no", "yes"]},
    "web_of_lies": {"kind": "literal", "values": ["No", "Yes"]},
    "word_sorting": {"kind": "word_sequence", "order_matters": True},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def normalize_question(text):
    """Only Unicode compatibility and whitespace; no semantic transformations."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def logiqa_identity(source_id, source_index):
    return f"logiqa2/test/{source_id}/row-{source_index:04d}"


def native_options(question):
    options = re.findall(r"^\(([A-Z])\) (.+)$", question, re.MULTILINE)
    require(bool(options), "native MCQ has no line-delimited options")
    require(len({label for label, _ in options}) == len(options), "duplicate option labels")
    return [{"label": label, "text": text} for label, text in options]


def normalize_option_text(text):
    """One uniform, gold-independent proposal, including native HTML entities."""
    text = normalize_question(html.unescape(text)).casefold()
    return text[:-1].rstrip() if text.endswith(".") else text


def choice_identity(payload, options):
    """Synthetic-only helper; preserve typed option/text identities.

    Accept an explicit letter, exact normalized option text, or agreeing letter
    and text. No substring search and no access to gold.
    """
    normalized = defaultdict(list)
    for option in options:
        normalized[normalize_option_text(option["text"])].append(option["label"])
    payload = payload.strip()
    match = re.fullmatch(r"\(([A-Z])\)(?:\s+(.+)|\.)?", payload)
    if match:
        letter, text = match.groups()
        if letter not in {o["label"] for o in options}:
            return {"status": "invalid_answer", "value": None}
        if text is not None and letter not in normalized.get(normalize_option_text(text), []):
            return {"status": "ambiguous_letter_text", "value": None}
        return {"status": "ok", "kind": "option", "value": letter}
    matches = normalized.get(normalize_option_text(payload), [])
    if len(matches) > 1:
        return {"status": "ambiguous_option_text", "value": None}
    if len(matches) == 1:
        return {"status": "ok", "kind": "option", "value": matches[0]}
    if not payload:
        return {"status": "invalid_answer", "value": None}
    return {"status": "ok", "kind": "text", "value": normalize_option_text(payload)}


def explicit_final_payload(text):
    """Proposed explicit-final-only extraction, exercised solely on synthetic text."""
    matches = re.findall(r"(?:^(?:Final answer:|Answer:)\s*|(?<!\S)So the answer is\s+)([^\n]+?)\s*$", text, re.MULTILINE)
    if not matches:
        return {"status": "no_explicit_final", "value": None}
    if len(set(matches)) != 1:
        return {"status": "ambiguous_final", "value": None}
    return {"status": "ok", "value": matches[-1]}


def native_payload(payload, spec):
    """Synthetic validation of native non-MCQ payloads; never used on predictions here."""
    value = payload.strip()
    if value.endswith("."):
        value = value[:-1].rstrip()
    kind = spec["kind"]
    if kind == "literal":
        valid = value in spec["values"]
    elif kind in {"signed_integer", "nonnegative_integer"}:
        valid = bool(re.fullmatch(r"-?\d+" if kind == "signed_integer" else r"\d+", value))
        if valid:
            value = str(int(value))
    elif kind == "bracket_sequence":
        valid = bool(value) and all(ch in spec["alphabet"] or ch.isspace() for ch in value)
        value = " ".join(ch for ch in value if not ch.isspace())
    elif kind == "word_sequence":
        valid = bool(re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+)*", value))
        value = " ".join(value.split())
    else:
        raise ValueError("not a native non-choice payload")
    return {"status": "ok", "value": value} if valid else {"status": "invalid_answer", "value": None}


def bbh_examples(text):
    """Drop author's canary header, retain the entire native instructional body."""
    require("\n-----\n" in text, "BBH prompt header delimiter missing")
    body = text.split("\n-----\n", 1)[1].strip()
    pieces = body.split("\nQ: ")
    require(len(pieces) == 4, "BBH requires exactly three native demonstrations")
    examples = []
    for piece in pieces[1:]:
        question, answer = piece.split("\nA: ", 1)
        examples.append({"question": question, "assistant_text": answer.strip()})
    return body, examples


def duplicate_groups(rows, normalized=False):
    groups = defaultdict(list)
    for row in rows:
        question = row["question"]
        # LogiQA identity includes context, question, and all native options.
        if row["benchmark"] == "logiqa2":
            question += "\n" + "\n".join(row["options"])
        groups[normalize_question(question) if normalized else question].append(row["identity"])
    return [ids for ids in groups.values() if len(ids) > 1]


def build(raw_root):
    raw_root = Path(raw_root)
    inputs, gold, demonstrations, tasks = [], [], [], []
    native_text_targets = []

    logiqa = read_jsonl(raw_root / "logiqa/logiqa/DATA/LOGIQA/test.txt")
    for i, row in enumerate(logiqa):
        require(len(row["options"]) == 4 and row["answer"] in range(4), "invalid LogiQA source")
        identity = logiqa_identity(row["id"], i)
        question = row["text"] + "\n\n" + row["question"]
        choices = "\n".join(f"({letter}) {text}" for letter, text in zip("ABCD", row["options"]))
        inputs.append({"schema": SCHEMA, "identity": identity, "benchmark": "logiqa2",
                       "task": "logiqa2", "source_id": row["id"], "source_index": i,
                       "question": question, "options": row["options"],
                       "answer_spec": {"kind": "choice", "labels": list("ABCD")},
                       "user_message": LOGIQA_INSTRUCTION + "\n\n" + question + "\n\n" + choices})
        gold.append({"identity": identity, "target": "ABCD"[row["answer"]], "source_answer": row["answer"]})
    tasks.append({"benchmark": "logiqa2", "task": "logiqa2", "n": len(logiqa), "fewshot_n": 0,
                  "answer_type": "choice", "language": "English", "split": "test"})

    math = read_jsonl(raw_root / "math500/test.jsonl")
    for i, row in enumerate(math):
        identity = "math500/" + row["unique_id"]
        inputs.append({"schema": SCHEMA, "identity": identity, "benchmark": "math500", "task": "math500",
                       "source_id": row["unique_id"], "source_index": i, "question": row["problem"],
                       "answer_spec": {"kind": "boxed_math"},
                       "user_message": MATH_INSTRUCTION + "\n\n" + row["problem"]})
        gold.append({"identity": identity, "target": row["answer"]})
    tasks.append({"benchmark": "math500", "task": "math500", "n": len(math), "fewshot_n": 0,
                  "answer_type": "boxed_math", "language": "English", "split": "test"})

    bbh_paths = sorted((raw_root / "bbh/bbh").glob("*.json"))
    require({p.stem for p in bbh_paths} == MCQ_TASKS | set(NATIVE_SPECS), "BBH full task membership differs")
    for path in bbh_paths:
        task = path.stem
        body, examples = bbh_examples((raw_root / "bbh/cot-prompts" / (task + ".txt")).read_text())
        demonstrations.append({"task": task, "source_path": "cot-prompts/" + task + ".txt",
                               "body": body, "examples": examples})
        rows = json.loads(path.read_text())["examples"]
        for i, row in enumerate(rows):
            identity = f"bbh/{task}/{i:04d}"
            if task in MCQ_TASKS:
                choices = native_options(row["input"])
                spec = {"kind": "native_choice", "options": choices}
                if not re.fullmatch(r"\([A-Z]\)", row["target"]):
                    native_text_targets.append({"identity": identity, "source_target": row["target"]})
            else:
                require(task in NATIVE_SPECS, "unclassified BBH task: " + task)
                spec = NATIVE_SPECS[task]
            inputs.append({"schema": SCHEMA, "identity": identity, "benchmark": "bbh", "task": task,
                           "source_id": i, "source_index": i, "question": row["input"], "answer_spec": spec,
                           "user_message": body + "\n\nQ: " + row["input"] + "\nA: Let's think step by step."})
            gold.append({"identity": identity, "target": row["target"]})
        tasks.append({"benchmark": "bbh", "task": task, "n": len(rows), "fewshot_n": len(examples),
                      "answer_type": "native_choice" if task in MCQ_TASKS else NATIVE_SPECS[task]["kind"],
                      "language": "English", "split": "bbh_native_file",
                      "examples_source": "cot-prompts/" + task + ".txt"})

    identities = [row["identity"] for row in inputs]
    require(len(identities) == len(set(identities)), "source identity collision")
    require(identities == [row["identity"] for row in gold], "gold membership/order differs")
    overlap = {}
    for method, transform in [("exact", lambda s: s), ("nfkc_whitespace", normalize_question)]:
        index = defaultdict(list)
        for row in inputs:
            index[transform(row["question"])].append(row["identity"])
        overlap[method] = [{"task": demo["task"], "example_index": i, "test_ids": index[transform(ex["question"]) ]}
                           for demo in demonstrations for i, ex in enumerate(demo["examples"])
                           if transform(ex["question"]) in index]
    source_ids = defaultdict(list)
    for i, row in enumerate(logiqa):
        source_ids[row["id"]].append(i)
    id_collisions = [{"source_id": source_id, "source_indices": indices,
                      "source_line_numbers": [i + 1 for i in indices],
                      "same_question_and_options": all(
                          all(logiqa[i][field] == logiqa[indices[0]][field] for field in ["text", "question", "options"])
                          for i in indices)}
                     for source_id, indices in source_ids.items() if len(indices) > 1]
    option_collisions = []
    for row in inputs:
        if row["answer_spec"]["kind"] == "native_choice":
            options = row["answer_spec"]["options"]
            if len({normalize_option_text(o["text"]) for o in options}) != len(options):
                option_collisions.append(row["identity"])
    report = {"n": len(inputs), "identity_unique": True, "gold_membership_and_order_equal": True,
              "logiqa_native_id_collisions": id_collisions,
              "native_option_normalization_collisions": option_collisions,
              "example_test_overlap": overlap, "native_nonletter_mcq_targets": native_text_targets,
              "duplicates_exact": duplicate_groups(inputs),
              "duplicates_nfkc_whitespace": duplicate_groups(inputs, normalized=True)}
    return inputs, gold, demonstrations, tasks, report


def prepare(source_root, output_root):
    source_root, output_root = Path(source_root), Path(output_root)
    require(not output_root.exists(), "use a fresh output directory")
    inputs, gold, demos, tasks, report = build(source_root / "raw")
    inference, scoring = output_root / "inference", output_root / "scoring"
    inference.mkdir(parents=True)
    scoring.mkdir()
    for benchmark in ["logiqa2", "math500", "bbh"]:
        ids = {r["identity"] for r in inputs if r["benchmark"] == benchmark}
        write_jsonl(inference / (benchmark + ".jsonl"), [r for r in inputs if r["identity"] in ids])
        write_jsonl(scoring / (benchmark + "_gold.jsonl"), [r for r in gold if r["identity"] in ids])
    write_jsonl(inference / "bbh_fewshot.jsonl", demos)
    sources = json.loads((source_root / "sources.json").read_text())
    metadata = {"schema": SCHEMA, "sources": sources, "tasks": tasks,
                "input_files": ["logiqa2.jsonl", "math500.jsonl", "bbh.jsonl"],
                "demonstration_file": "bbh_fewshot.jsonl", "target_gold_loaded": False,
                "chat_template_binding": "Gate B: native tokenizer apply_chat_template; no thinking template",
                "max_new_tokens_proposal": 8192, "sample_order": "native per file; BBH filename lexical order"}
    (inference / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    (output_root / "preparation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return metadata, report


def verify_package(root, reference=None):
    """Direct full-content/membership reread, without content digests."""
    root = Path(root)
    metadata = json.loads((root / "inference/metadata.json").read_text())
    inputs = [r for f in metadata["input_files"] for r in read_jsonl(root / "inference" / f)]
    require(all("target" not in r and "answer" not in r and "solution" not in r for r in inputs), "gold in input fields")
    require(len({r["identity"] for r in inputs}) == len(inputs), "input identities repeat")
    gold = [r for benchmark in ["logiqa2", "math500", "bbh"]
            for r in read_jsonl(root / "scoring" / (benchmark + "_gold.jsonl"))]
    require([r["identity"] for r in inputs] == [r["identity"] for r in gold], "gold join incomplete")
    for task in metadata["tasks"]:
        require(sum(r["task"] == task["task"] for r in inputs) == task["n"], "task count mismatch")
    compared = []
    if reference is not None:
        for scope in ["inference", "scoring"]:
            expected = sorted(p.name for p in (Path(reference) / scope).iterdir())
            require(expected == sorted(p.name for p in (root / scope).iterdir()), "file membership differs")
            for name in expected:
                actual = root / scope / name
                original = Path(reference) / scope / name
                require(actual.read_text() == original.read_text(), "direct reread differs: " + name)
                compared.append(scope + "/" + name)
    return {"status": "COMPLETE", "n": len(inputs), "tasks": len(metadata["tasks"]),
            "gold_join": "complete_and_ordered", "direct_compared_files": compared}
