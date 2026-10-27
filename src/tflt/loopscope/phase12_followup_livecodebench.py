"""Prepare official LCB v5 text assets without importing or executing source code.

Private tests remain their original opaque strings. The official runner and
problem starter/answer code are data, never imported, unpickled, or executed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import unicodedata


BENCHMARK = "livecodebench_v5"
HF_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
RUNNER_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
SYSTEM_MESSAGE = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)
FORMAT_STARTER = (
    "You will use the following starter code to write the solution to the problem "
    "and enclose your code within delimiters."
)
FORMAT_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the python program runs, it reads the inputs, runs the algorithm "
    "and writes output to STDOUT."
)


def render_user_message(problem: str, starter_code: str) -> str:
    """Literal generic-question template from the pinned official prompt source."""
    prompt = f"### Question:\n{problem}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMAT_STARTER}\n```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMAT_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def extract_code_text(model_output: str) -> str:
    """Text-only equivalent of official extract_code for generic chat style."""
    lines = model_output.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return ""
    return "\n".join(lines[fences[-2] + 1:fences[-1]])


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_line(handle, value: object) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def synthetic_static_checks() -> dict:
    """Only author-written strings; no generated/problem code is evaluated."""
    assert extract_code_text("plain prose") == ""
    assert extract_code_text("```python\nprint(1)\n```") == "print(1)"
    assert extract_code_text("```python\nfirst\n```\ntext\n```python\nlast\n```") == "last"
    assert extract_code_text("```python\nunclosed") == ""
    assert "# YOUR CODE HERE" in render_user_message("Synthetic sum question", "")
    assert "class Solution:" in render_user_message("Synthetic function question", "class Solution:\n    pass")
    assert normalized("Ａ  B\nC") == "A B C"
    return {"cases": 7, "result": "PASS", "unknown_code_executed": False}


def prepare(root: Path) -> dict:
    raw = root / "raw/test5.jsonl"
    names = ("inference.jsonl", "scoring.jsonl", "examples.jsonl", "source_metadata.json", "audit.json")
    if any((root / name).exists() for name in names):
        raise FileExistsError("Prepared files already exist; preserve the existing attempt")
    if raw.stat().st_size != 557699297:
        raise ValueError("Official source download has not completed")
    ids, dates, questions, public_counts, private_sizes = [], [], [], [], []
    platform_counts, modes, difficulties = Counter(), Counter(), Counter()
    seen_ids, exact, norm = set(), defaultdict(list), defaultdict(list)
    outside_date_window = []
    source_fields = None
    with raw.open(encoding="utf-8") as source, \
         (root / "inference.jsonl").open("x", encoding="utf-8") as infer, \
         (root / "scoring.jsonl").open("x", encoding="utf-8") as score, \
         (root / "examples.jsonl").open("x", encoding="utf-8") as examples:
        for index, line in enumerate(source):
            row = json.loads(line)
            if source_fields is None:
                source_fields = sorted(row)
            if sorted(row) != source_fields:
                raise ValueError("Source fields differ by row")
            native_id = f"{row['platform']}/{row['question_id']}"
            identity = f"{BENCHMARK}:{native_id}"
            if identity in seen_ids:
                raise ValueError("Official platform/question_id collision")
            seen_ids.add(identity)
            public = json.loads(row["public_test_cases"])
            metadata = json.loads(row["metadata"])
            if not isinstance(public, list) or not public:
                raise ValueError("Missing public test examples")
            for case in public:
                if set(case) != {"input", "output", "testtype"} or case["testtype"] not in {"stdin", "functional"}:
                    raise ValueError("Unexpected public test case fields")
            if not isinstance(row["private_test_cases"], str) or not row["private_test_cases"]:
                raise ValueError("Missing original private test payload")
            # Do not decode compressed data or call pickle.loads. Preserve exactly.
            mode = "functional" if row["starter_code"] else "stdin"
            if {case["testtype"] for case in public} != {mode}:
                raise ValueError("Public mode and starter code disagree")
            question = row["question_content"]
            common = {"identity": identity, "benchmark": BENCHMARK, "task": "codegeneration",
                      "source_id": native_id, "source_index": index, "split": "test", "language": "en",
                      "platform": row["platform"], "question_id": row["question_id"],
                      "contest_id": row["contest_id"], "contest_date": row["contest_date"]}
            inference = {**common, "problem": question, "question_title": row["question_title"],
                         "starter_code": row["starter_code"], "system_message": SYSTEM_MESSAGE,
                         "user_message": render_user_message(question, row["starter_code"]),
                         "answer_spec": {"type": "python_program", "mode": mode,
                                         "format": "fenced_python_code", "candidate_language": "Python"},
                         "fewshot_sample_ids": [], "target_gold_loaded": False,
                         "prompt_spec": "official_generic_chat_zero_shot_proposal",
                         "population_status": "OFFICIAL_V5_TEST5_FULL_167_PREPARATION",
                         "report_membership_status": "REPORT_MEMBERSHIP_NOT_CONFIRMED"}
            scoring = {**common, "public_test_cases": public,
                       "private_test_cases": row["private_test_cases"],
                       "private_payload_handling": "OPAQUE_OFFICIAL_STRING_NOT_DECODED_ON_HOST",
                       "metadata": metadata, "official_metadata_string": row["metadata"],
                       "evaluation_test_order": "public_then_private",
                       "official_runner_revision": RUNNER_REVISION}
            if any(key in inference for key in ("private_test_cases", "metadata", "gold", "solution", "target")):
                raise ValueError("Scoring information leaked into inference")
            write_line(infer, inference)
            write_line(score, scoring)
            write_line(examples, {**common, "kind": "public_problem_examples", "used_as_fewshot": False,
                                  "public_test_cases": public,
                                  "prompt_note": "Official prompt uses question_content, whose public samples are retained verbatim"})
            ids.append(identity)
            dates.append(row["contest_date"])
            questions.append(question)
            public_counts.append(len(public))
            private_sizes.append(len(row["private_test_cases"]))
            platform_counts[row["platform"]] += 1
            modes[mode] += 1
            difficulties[row["difficulty"]] += 1
            exact[question].append(identity)
            norm[normalized(question)].append(identity)
            date = datetime.fromisoformat(row["contest_date"])
            if not datetime(2024, 10, 1) <= date < datetime(2025, 2, 1):
                outside_date_window.append({"identity": identity, "source_index": index,
                                            "contest_date": row["contest_date"]})
    if len(ids) != 167:
        raise ValueError("Official v5 full membership differs from directly inspected 167 rows")
    # Base-model examples are optional author references, not inserted in this chat proposal.
    example_overlap = []
    optional_author_examples = []
    for kind in ("func", "stdin"):
        path = root / f"raw/official_repo/lcb_runner/prompts/few_shot_examples/generation/{kind}.json"
        for index, example in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            exact_matches = [ids[i] for i, q in enumerate(questions) if q == example["question"]]
            normalized_matches = [ids[i] for i, q in enumerate(questions) if normalized(q) == normalized(example["question"])]
            item = {"source_file": str(path.relative_to(root)), "source_index": index,
                    "used_in_chat_proposal": False, "exact_matches": exact_matches,
                    "normalized_matches": normalized_matches}
            optional_author_examples.append(item)
            if exact_matches or normalized_matches:
                example_overlap.append(item)
    reread_ids, opaque_preserved = [], True
    with raw.open(encoding="utf-8") as source, (root / "scoring.jsonl").open(encoding="utf-8") as scores:
        for source_line, score_line in zip(source, scores):
            original, scoring = json.loads(source_line), json.loads(score_line)
            reread_ids.append(scoring["identity"])
            opaque_preserved &= original["private_test_cases"] == scoring["private_test_cases"]
    inference_rows = [json.loads(line) for line in (root / "inference.jsonl").open(encoding="utf-8")]
    if reread_ids != ids or [r["identity"] for r in inference_rows] != ids or not opaque_preserved:
        raise ValueError("Direct readback identity/private payload preservation failed")
    metadata = {
        "benchmark": BENCHMARK, "hf_repo": "livecodebench/code_generation_lite", "hf_revision": HF_REVISION,
        "hf_config": "v5", "source_file": "test5.jsonl", "source_bytes": raw.stat().st_size,
        "source_url": f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{HF_REVISION}/test5.jsonl",
        "loader_url": f"https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/{HF_REVISION}/code_generation_lite.py",
        "runner_repo": "LiveCodeBench/LiveCodeBench", "runner_revision": RUNNER_REVISION,
        "runner_url": f"https://github.com/LiveCodeBench/LiveCodeBench/tree/{RUNNER_REVISION}",
        "license": {"hf_readme_yaml": "cc (unspecified CC variant)", "hf_loader_info": "MIT License",
                    "official_runner_license": "MIT", "discrepancy_preserved": True},
        "split": "test", "language": "en", "N": len(ids), "native_order_preserved": True,
        "date_min": min(dates), "date_max": max(dates), "platform_counts": dict(platform_counts),
        "mode_counts": dict(modes), "difficulty_counts": dict(difficulties), "source_fields": source_fields,
        "identities": ids, "dates_by_identity": dict(zip(ids, dates)),
        "release_definitions": {"release_v5": "cumulative test.jsonl,test2.jsonl,test3.jsonl,test4.jsonl,test5.jsonl (880 per official README)",
                                "v5": "test5.jsonl only (167 directly read)",
                                "v4_v5": "test4.jsonl + test5.jsonl; not equivalent to Oct2024 onwards"},
        "preparation_membership_decision": "Planning2026-10-27: official v5/test5 full167 retained; strict date164 only membership reference; cumulative880 excluded",
        "report_membership_status": "REPORT_MEMBERSHIP_NOT_CONFIRMED",
        "requested_date_semantics": "Official v5/test5 full membership takes precedence for preparation; Qwen report exact-set reproduction not claimed",
        "strict_half_open_date_candidate": {"start_inclusive": "2024-10-01", "end_exclusive": "2025-02-01",
                                             "N": len(ids) - len(outside_date_window), "outside_members": outside_date_window},
        "public_examples_total": sum(public_counts), "private_payloads": len(private_sizes),
        "private_payloads_decoded": False, "prompt_proposal": "official generic chat zero-shot Python template",
        "prompt_source": "raw/official_repo/lcb_runner/prompts/code_generation.py::get_generic_question_template_answer",
        "formal_inference_authorized": False}
    audit = {"benchmark": BENCHMARK, "N": len(ids), "identity_unique": len(set(ids)),
             "inference_rows": len(inference_rows), "scoring_rows": len(reread_ids), "examples_rows": len(ids),
             "identity_order_direct_readback": True, "opaque_private_payload_direct_readback": opaque_preserved,
             "inference_fields": sorted(inference_rows[0]), "gold_private_fields_absent_from_inference": True,
             "exact_duplicate_groups": [group for group in exact.values() if len(group) > 1],
             "normalized_duplicate_groups": [group for group in norm.values() if len(group) > 1],
             "normalization": "Unicode NFKC then whitespace collapse; direct text comparison; no digests",
             "optional_author_base_examples": optional_author_examples, "example_test_overlaps": example_overlap,
             "public_examples_are_own_problem_samples": True,
             "synthetic_static_checks": synthetic_static_checks(), "scorer_execution_validated": False,
             "unknown_code_execution": False, "private_deserialization_on_host": False,
             "preparation_membership_frozen": "official_v5_test5_full167",
             "formal_experiment_contract_pending": True,
             "report_membership_status": "REPORT_MEMBERSHIP_NOT_CONFIRMED",
             "outside_requested_half_open_window": outside_date_window}
    write_json(root / "source_metadata.json", metadata)
    write_json(root / "audit.json", audit)
    return {"N": len(ids), "date_min": min(dates), "date_max": max(dates),
            "date_exceptions": outside_date_window, "public_samples": sum(public_counts),
            "exact_duplicate_groups": len(audit["exact_duplicate_groups"]),
            "normalized_duplicate_groups": len(audit["normalized_duplicate_groups"]),
            "optional_fewshot_overlaps": len(example_overlap), "private_payloads_preserved": opaque_preserved}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root), ensure_ascii=False, indent=2))
