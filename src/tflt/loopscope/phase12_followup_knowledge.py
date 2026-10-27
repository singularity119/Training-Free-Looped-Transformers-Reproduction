"""CPU-only AIME2025/SuperGPQA preparation; no model or score unsealing.

Raw data and reference source code are read as data. Downloaded code is never
imported or executed. Prompt/scorer choices remain proposals for a later Gate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata


AIME_REPO = "opencompass/AIME2025"
AIME_REVISION = "a6ad95f611d72cf628a80b58bd0432ef6638f958"
SUPER_REPO = "m-a-p/SuperGPQA"
SUPER_REVISION = "4430d4458112c7d4497fdcf94d7cc223313d6acf"
SUPER_CODE_REVISION = "e31e8bf3e7089aef808be5ddecafd4538dee6e41"
AIME_PROMPT = "{problem}\nRemember to put your final answer within \\boxed{}."
AIME_CODE_REVISION = "7562df9959e000bbf6eb5e2173ebd45fa2a28fa3"


def read_jsonl(path: Path) -> list[dict]:
    # JSON Lines records are LF separated; str.splitlines also splits some
    # Unicode characters that may occur inside a valid native JSON string.
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=True, indent=2)
        handle.write("\n")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def duplicate_groups(rows: list[dict], value) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        groups[value(row)].append(row["identity"])
    return [ids for ids in groups.values() if len(ids) > 1]


def yaml_block(path: Path) -> str:
    """Read the known author's single literal block without executing YAML."""
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[0].strip() == "prompt_format:"
    assert lines[1].strip() == "- |"
    return "\n".join(line[4:] if line.startswith("    ") else line
                     for line in lines[2:])


def author_five_shot_examples(path: Path) -> list[dict]:
    rendered = yaml_block(path).format("__EVALUATION_QUESTION__")
    sections = re.split(r"(?m)^Question:\s*\n", rendered)[1:]
    assert len(sections) == 6
    result = []
    for index, section in enumerate(sections[:5]):
        question, response = section.split("\nAnswer:", 1)
        stem = re.split(r"(?m)^A\) ", question, maxsplit=1)[0].strip()
        result.append({
            "identity": f"supergpqa/author-five-shot/example{index + 1}",
            "benchmark": "supergpqa", "task": "author-five-shot-reference",
            "source_index": index, "problem": stem,
            "user_message": question.strip(), "assistant_message": response.strip(),
            "selection_status": "REFERENCE_ONLY_NOT_SELECTED",
            "source": "config/prompt/five-shot.yaml",
            "source_revision": SUPER_CODE_REVISION,
        })
    return result


def prepare_aime(root: Path) -> dict:
    inputs, golds = [], []
    counts = {}
    annotated_answers = []
    for task in ("AIME2025-I", "AIME2025-II"):
        # Native filenames preserve uppercase Roman numerals.
        source = root / "raw" / ("aime2025-" + task.split("-")[-1] + ".jsonl")
        rows = read_jsonl(source)
        counts[task] = len(rows)
        assert len(rows) == 15
        for index, raw in enumerate(rows):
            assert set(raw) == {"question", "answer"}
            answer = raw["answer"].strip()
            native_number = re.fullmatch(r"([0-9]{1,3})(?:\^\\circ)?", answer)
            assert native_number, (task, index)
            integer_answer = int(native_number.group(1))
            assert 0 <= integer_answer <= 999
            identity = f"aime2025/{task}/test/row{index:06d}"
            common = {"identity": identity, "benchmark": "aime2025", "task": task,
                      "source_id": f"{task}:problem{index + 1:02d}",
                      "source_index": index, "split": "test", "language": "en"}
            inputs.append({**common, "problem": raw["question"],
                "user_message": AIME_PROMPT.replace("{problem}", raw["question"]),
                "answer_spec": {"type": "integer", "minimum": 0, "maximum": 999,
                                "canonical_format": "three_decimal_digits",
                                "final_format_proposal": "last_complete_boxed_integer"}})
            if answer != native_number.group(1):
                annotated_answers.append({"identity": identity,
                    "annotation_type": "native integer with LaTeX degree suffix; original and canonical values only in scoring.jsonl"})
            golds.append({**common, "answer": raw["answer"],
                          "canonical_answer": f"{integer_answer:03d}",
                          "original_problem_number": index + 1})
    reference = read_jsonl(root / "raw" / "reference_math_ai_test.jsonl")
    assert len(reference) == 30
    answers_equal = all(int(g["canonical_answer"]) == int(r["answer"])
                        for g, r in zip(golds, reference))
    audit = {
        "status": "DATA_READY_SCIENTIFIC_CONFIGURATION_UNFROZEN",
        "rows": len(inputs), "counts": counts,
        "unique_identities": len({r["identity"] for r in inputs}),
        "source_id_policy": "No native ID field; source config plus original 1-based problem number; source_index is zero-based.",
        "exact_problem_duplicate_groups": duplicate_groups(inputs, lambda r: r["problem"]),
        "normalized_problem_duplicate_groups": duplicate_groups(inputs, lambda r: normalized(r["problem"])),
        "selected_examples": 0, "example_overlap": [],
        "native_answer_unit_annotations_scoring_only": annotated_answers,
        "cross_reference": {"repo": "math-ai/aime25", "revision": "563bb8404243c5f09de6ec262f2db674fe5bce9b",
            "split": "test", "rows": len(reference), "all_30_integer_answers_equal_in_native_order": answers_equal,
            "exact_problem_text_matches": sum(i["problem"] == r["problem"] for i, r in zip(inputs, reference)),
            "normalized_problem_text_matches": sum(normalized(i["problem"]) == normalized(r["problem"]) for i, r in zip(inputs, reference))},
        "gold_free_input_keys": sorted(inputs[0]),
        "gold_fields_absent_from_inputs": all(not ({"answer", "canonical_answer", "solution", "difficulty"} & set(r)) for r in inputs),
        "test_outcomes_read": False, "generated_code_executed": False,
    }
    assert answers_equal
    metadata = {
        "benchmark": "aime2025", "source_repo": AIME_REPO, "source_revision": AIME_REVISION,
        "source_url": "https://huggingface.co/datasets/opencompass/AIME2025",
        "publisher_role": "OpenCompass primary evaluation distribution; not the MAA original exam publication",
        "upstream_exam_organizer": "Mathematical Association of America (MAA)",
        "upstream_exam_reference": "https://maa.org/news/aime-thresholds-are-available/",
        "exam_dates": {"AIME2025-I": "2025-02-06", "AIME2025-II": "2025-02-12"},
        "license_declared_by_distribution": "MIT (HF card)",
        "underlying_exam_rights": "Distribution card does not establish a separate MAA relicensing grant; original exam copyright remains attributable to MAA.",
        "configs": [{"config": t, "split": "test", "rows": n} for t, n in counts.items()],
        "language": "en", "rows": 30, "selected_fewshot": 0,
        "prompt_proposal": AIME_PROMPT,
        "prompt_source": "open-compass/opencompass/opencompass/configs/datasets/aime2025/aime2025_cascade_eval_gen_5e9f4f.py",
        "prompt_code_revision": AIME_CODE_REVISION,
        "author_scorer_reference": "MATHVerifyEvaluator then GenericLLMEvaluator cascade in the same source; not executed or adopted. Pure integer rules below are a distinct pending proposal.",
        "prompt_status": "PROPOSAL_NOT_AUTHORIZED_FOR_INFERENCE",
        "generation_budget_sampling_model_panel_statistics": "UNFROZEN; no inference authorization",
        "scorer_proposal": {"name": "aime_integer_final_v1_proposal", "answer_range": [0, 999],
            "extract": "Final complete braced boxed decimal integer, or an explicit final Answer: decimal integer line; no arbitrary CoT number fallback.",
            "comparison": "Integer exact match; leading zero padding does not change value; reject negatives, decimals, fractions, out-of-range and multiple answers.",
            "dependencies": "Python standard library only; local checked with Python 3.9.6",
            "timeout_seconds": 5, "timeout_scope": "outer isolated CPU worker per item",
            "metric": "Single-completion accuracy/pass@1 only after sampling is frozen; repeated-sample mean pass@1 and pass@k are distinct and unapproved."},
        "reference_source": "reference_matharena_eval.yaml confirms author-published 2x15 scope and 0..999 answer domain; not canonical membership.",
    }
    write_jsonl(root / "inference.jsonl", inputs)
    write_jsonl(root / "scoring.jsonl", golds)
    write_jsonl(root / "examples.jsonl", [])
    write_json(root / "source_metadata.json", metadata)
    write_json(root / "audit.json", audit)
    return audit


def prepare_supergpqa(root: Path) -> dict:
    rows = read_jsonl(root / "raw" / "SuperGPQA-all.jsonl")
    assert len(rows) == 26529
    code_root = root / "raw" / "author_code"
    assert read_jsonl(code_root / "data" / "SuperGPQA-all.jsonl") == rows
    template = yaml_block(code_root / "config" / "prompt" / "zero-shot.yaml")
    examples = author_five_shot_examples(code_root / "config" / "prompt" / "five-shot.yaml")
    inputs, golds = [], []
    for index, raw in enumerate(rows):
        assert 4 <= len(raw["options"]) <= 10
        label = raw["answer_letter"]
        assert label in "ABCDEFGHIJ"[:len(raw["options"])]
        assert raw["options"][ord(label) - 65] == raw["answer"]
        common = {"identity": f"supergpqa/SuperGPQA-all/train/{raw['uuid']}",
            "benchmark": "supergpqa", "task": "SuperGPQA-all", "source_id": raw["uuid"],
            "source_index": index, "split": "train", "language": "en"}
        question = raw["question"] + "\n" + "\n".join(
            f"{chr(65+i)}) {option}" for i, option in enumerate(raw["options"]))
        inputs.append({**common, "problem": raw["question"], "options": raw["options"],
            "user_message": template.format(question),
            "answer_spec": {"type": "multiple_choice", "legal_labels": list("ABCDEFGHIJ"[:len(raw["options"])]),
                            "final_format_proposal": "Answer: LETTER"}})
        golds.append({**common, **{k: v for k, v in raw.items() if k not in {"uuid", "question", "options"}}})
    exact_tests = defaultdict(list)
    norm_tests = defaultdict(list)
    for row in inputs:
        exact_tests[row["problem"]].append(row["identity"])
        norm_tests[normalized(row["problem"])].append(row["identity"])
    overlap = []
    for ex in examples:
        exact = exact_tests.get(ex["problem"], [])
        norm = norm_tests.get(normalized(ex["problem"]), [])
        if exact or norm:
            overlap.append({"example_identity": ex["identity"], "exact_test_identities": exact,
                            "normalized_test_identities": norm})
    audit = {
        "status": "DATA_READY_SCIENTIFIC_CONFIGURATION_UNFROZEN", "rows": len(inputs),
        "unique_identities": len({r["identity"] for r in inputs}),
        "unique_native_uuid": len({r["uuid"] for r in rows}),
        "option_count_distribution": dict(sorted(Counter(len(r["options"]) for r in rows).items())),
        "discipline_count": len({r["discipline"] for r in rows}),
        "field_count": len({r["field"] for r in rows}),
        "subfield_count": len({r["subfield"] for r in rows}),
        "discipline_rows": dict(sorted(Counter(r["discipline"] for r in rows).items())),
        "difficulty_rows_scoring_only": dict(sorted(Counter(r["difficulty"] for r in rows).items())),
        "exact_problem_duplicate_groups": duplicate_groups(inputs, lambda r: r["problem"]),
        "normalized_problem_duplicate_groups": duplicate_groups(inputs, lambda r: normalized(r["problem"])),
        "exact_problem_options_duplicate_groups": duplicate_groups(inputs, lambda r: json.dumps([r["problem"], r["options"]])),
        "duplicate_option_content_rows": [r["uuid"] for r in rows if len(set(r["options"])) != len(r["options"])],
        "answer_label_content_mismatch": 0,
        "native_dataset_equal_to_author_code_copy_by_direct_comparison": True,
        "selected_examples": 0, "reference_only_author_examples": len(examples),
        "reference_example_test_overlap": overlap,
        "gold_free_input_keys": sorted(inputs[0]),
        "gold_fields_absent_from_inputs": all(not ({"answer", "answer_letter", "solution", "difficulty", "is_calculation", "discipline", "field", "subfield"} & set(r)) for r in inputs),
        "test_outcomes_read": False, "generated_code_executed": False,
    }
    metadata = {
        "benchmark": "supergpqa", "source_repo": SUPER_REPO, "source_revision": SUPER_REVISION,
        "source_url": "https://huggingface.co/datasets/m-a-p/SuperGPQA",
        "author_code_repo": "https://github.com/SuperGPQA/SuperGPQA", "author_code_revision": SUPER_CODE_REVISION,
        "native_file": "SuperGPQA-all.jsonl", "config": "default", "hub_split": "train",
        "evaluation_scope": "All 26529 items; Hub train is the released evaluation population, no Diamond substitution or difficulty filtering.",
        "license": "ODC-BY; third-party original-content licenses and attribution remain applicable (see raw/README.md).",
        "language": "en", "rows": len(inputs),
        "native_ids": "uuid; retained verbatim, source_index is zero-based file order",
        "prompt_source": "config/prompt/zero-shot.yaml plus infer/data_loader.py at author_code_revision",
        "prompt_status": "AUTHOR_ZERO_SHOT_READY_PROPOSAL_NOT_FROZEN",
        "selected_fewshot": 0, "reference_only_five_shot_examples": len(examples),
        "reference_examples_status": "Kept in examples.jsonl with selection_status=REFERENCE_ONLY_NOT_SELECTED; never silently prepended.",
        "generation_budget_sampling_model_panel_statistics": "UNFROZEN; no inference authorization",
        "author_scorer_spec": {"source": "eval/eval.py at author_code_revision",
            "functions": ["safe_regex_search", "extract_option_labels", "extract_option_content", "calculate_accuracy"],
            "zero_shot_order": "Try 3 label patterns on last line, then full response; if no label, try 3 option-content patterns on last line, then full response; map text to original option index; exact answer_letter match.",
            "label_domain_in_author_code": "ABCDEFGHIJ globally; actual per-item legal labels are provided separately in answer_spec.",
            "timeout": "Author uses timeout_decorator.timeout(5) per regex search; any faithful full-response adapter additionally needs bounded whole-item CPU timeout.",
            "requirements_status": "Author requirements.txt is not a complete locked scoring environment; timeout_decorator/pandas/tqdm appear in scorer imports but are not fully pinned there.",
            "ready_adapter_dependency_proposal": "Python3.12.14 stdlib re/json + timeout-decorator==0.5.0 if retaining author's signal wrapper; no pandas/Excel dependency needed for scalar accuracy.",
            "metric": "Author exact sample-level overall accuracy; discipline/field/subfield/difficulty aggregates remain descriptive until later statistical contract.",
            "scientific_decision_pending": "Choose faithful author last-line-then-fulltext fallback versus stricter explicit-final-answer extraction before any inference/outcome; do not silently substitute the Phase12 prior benchmark scorer."},
    }
    write_jsonl(root / "inference.jsonl", inputs)
    write_jsonl(root / "scoring.jsonl", golds)
    write_jsonl(root / "examples.jsonl", examples)
    write_json(root / "source_metadata.json", metadata)
    write_json(root / "audit.json", audit)
    return audit


def extract_aime_proposal(completion: str) -> tuple[str | None, str]:
    """Small declared integer-format proposal, not a frozen experiment scorer."""
    boxed = list(re.finditer(r"\\boxed\{([^{}]*)\}", completion))
    if "\\boxed" in completion:
        last_start = completion.rfind("\\boxed")
        if not boxed or boxed[-1].start() != last_start:
            return None, "MALFORMED_FINAL_BOX"
        candidate = boxed[-1].group(1).strip()
    else:
        match = re.fullmatch(r"\s*(?:Final\s+)?Answer\s*:\s*([0-9]{1,3})\s*[.]?\s*", completion.rstrip().split("\n")[-1], re.I)
        if not match:
            return None, "NO_EXPLICIT_FINAL"
        candidate = match.group(1)
    if not re.fullmatch(r"[0-9]{1,3}", candidate) or not 0 <= int(candidate) <= 999:
        return None, "INVALID_INTEGER"
    return f"{int(candidate):03d}", "PARSED"


def extract_supergpqa_canonical_proposal(completion: str, options: list[str]) -> tuple[str | None, str]:
    """Validate canonical author-prompt output only; not full author fallback."""
    last_line = completion.rstrip().split("\n")[-1]
    match = re.fullmatch(r"\s*Answer\s*:\s*([A-J])\s*[.]?\s*", last_line, re.I)
    if match:
        label = match.group(1).upper()
        return (label, "PARSED") if ord(label) - 65 < len(options) else (None, "OUT_OF_DOMAIN")
    text_match = re.fullmatch(r"\s*Answer\s*:\s*(.*?)\s*", last_line, re.I)
    if text_match:
        choices = [i for i, value in enumerate(options) if value == text_match.group(1)]
        if len(choices) == 1:
            return chr(65 + choices[0]), "PARSED_TEXT"
        if len(choices) > 1:
            return None, "AMBIGUOUS_TEXT"
    return None, "NO_CANONICAL_FINAL"


def synthetic_checks() -> dict:
    cases = [(r"Reasoning; \boxed{7}", "007", "PARSED"),
             (r"\boxed{000}", "000", "PARSED"),
             (r"\boxed{999}", "999", "PARSED"),
             ("Answer: 007", "007", "PARSED"),
             (r"\boxed{-1}", None, "INVALID_INTEGER"),
             (r"\boxed{1000}", None, "INVALID_INTEGER"),
             (r"\boxed{7.0}", None, "INVALID_INTEGER"),
             (r"\boxed{1/2}", None, "INVALID_INTEGER"),
             ("We considered 7.", None, "NO_EXPLICIT_FINAL"),
             (r"\boxed{1} then \boxed{2", None, "MALFORMED_FINAL_BOX")]
    results = [{"input": x, "observed": list(extract_aime_proposal(x)),
                "expected": [answer, status],
                "ok": extract_aime_proposal(x) == (answer, status)} for x, answer, status in cases]
    assert all(r["ok"] for r in results)
    super_cases = [
        ("Reasoning\nAnswer: J", [str(i) for i in range(10)], "J", "PARSED"),
        ("Answer: A.", ["red", "green", "blue", "black"], "A", "PARSED"),
        ("Answer: green", ["red", "green", "blue", "black"], "B", "PARSED_TEXT"),
        ("Answer: J", ["red", "green", "blue", "black"], None, "OUT_OF_DOMAIN"),
        ("I considered A and J.", [str(i) for i in range(10)], None, "NO_CANONICAL_FINAL"),
        ("Answer: A or B", ["red", "green", "blue", "black"], None, "NO_CANONICAL_FINAL"),
        ("Answer: red", ["red", "red", "blue", "black"], None, "AMBIGUOUS_TEXT"),
    ]
    super_results = [{"input": text, "observed": list(extract_supergpqa_canonical_proposal(text, options)),
                      "expected": [answer, status],
                      "ok": extract_supergpqa_canonical_proposal(text, options) == (answer, status)}
                     for text, options, answer, status in super_cases]
    assert all(r["ok"] for r in super_results)
    return {"synthetic_only": True, "aime_integer_cases": results,
            "supergpqa_canonical_subset_cases": super_results,
            "passed": len(results) + len(super_results), "total": len(results) + len(super_results),
            "author_code_executed": False,
            "supergpqa_author_scorer_status": "SOURCE_INSPECTED_SPEC_READY_NOT_EXECUTED; canonical output subset tested separately, full fallback and timeout integration remain later Gate work"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"aime2025": prepare_aime(args.root / "aime2025"),
                      "supergpqa": prepare_supergpqa(args.root / "supergpqa")}, ensure_ascii=True, indent=2))
    write_json(args.root / "aime2025" / "synthetic_checks.json", synthetic_checks())


if __name__ == "__main__":
    main()
