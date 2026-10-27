"""CPU-only prompt revision and planned AIME rollout identities.

No score reader, model, sampling runtime, or current Phase12 worker is imported.
The report-alignment proposal deliberately preserves unknown rollout counts.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import re
import shutil
from string import Formatter
import unicodedata


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows):
    with Path(path).open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def author_template(path):
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    require(lines[0].strip() == "prompt_format:" and lines[1].strip() == "- |", "author literal template differs")
    template = "\n".join(line[4:] if line.startswith("    ") else line for line in lines[2:])
    fields = [field for _, field, _, _ in Formatter().parse(template) if field is not None]
    require(fields == [""], "author five-shot template must have one query slot")
    return template


def confirm_author_cot_examples(template, examples):
    rendered = template.format("__CURRENT_QUERY__")
    sections = re.split(r"(?m)^Question:\s*\n", rendered)[1:]
    require(len(sections) == 6 and len(examples) == 5, "five demonstrations plus one query required")
    for section, example in zip(sections[:5], examples):
        question, rationale = section.split("\nAnswer:", 1)
        require(question.strip() == example["user_message"], "author demonstration question differs")
        require(rationale.strip() == example["assistant_message"], "author demonstration rationale differs")
        require(rationale.strip().startswith("Let's think step by step."), "author demonstration lacks its CoT cue")
        reasoning, final = rationale.rsplit("\nAnswer:", 1)
        require(len(reasoning.split()) > 30 and re.fullmatch(r"\s*[A-J][.]?\s*", final),
                "author rationale/final structure not established")
    return True


def render_supergpqa(row, template):
    question = row["problem"] + "\n" + "\n".join(
        f"{chr(65+i)}) {option}" for i, option in enumerate(row["options"]))
    result = copy.deepcopy(row)
    result["user_message"] = template.format(question)
    result["qwen_alignment"] = {
        "prepared_shots": 5, "prepared_cot": True,
        "author_template_revision": "e31e8bf3e7089aef808be5ddecafd4538dee6e41",
        "status": "SHOT_COT_ALIGNED_EXACT_QWEN_TEMPLATE_UNVERIFIED",
        "text_packing": "one complete author prompt; native chat binding not yet frozen",
        "rollouts_per_question": None,
    }
    return result


def aime_rollout_identities(rows):
    identities = [row["identity"] for row in rows]
    require(len(identities) == len(set(identities)), "AIME sample identities repeat")
    return [{"identity": row["identity"], "benchmark": "aime2025", "task": row["task"],
             "source_id": row["source_id"], "source_index": row["source_index"],
             "rollout_index": index, "rollout_id": row["identity"] + f"/rollout-{index:03d}"}
            for row in rows for index in range(64)]


def validate_proposal(proposal):
    require(proposal["datasets"]["aime2025"]["rollouts_per_question"] == 64, "AIME report count differs")
    for benchmark in ("autologi", "zebralogic", "livecodebench", "supergpqa"):
        require(proposal["datasets"][benchmark]["rollouts_per_question"] is None,
                "unreported rollout count acquired an implicit default")
    require(proposal["effective_sampling_parameters"] is None, "reference sampling became effective settings")
    require(proposal["no_implicit_defaults"]["inference_ready"] is False, "preparation is not inference authority")


def prepare(old_root, output_root, proposal_path):
    old_root, output_root = Path(old_root), Path(output_root)
    require(not output_root.exists(), "use a fresh alignment output directory")
    proposal = json.loads(Path(proposal_path).read_text())
    validate_proposal(proposal)
    source_inputs = old_root / "package_final/inference"
    old_super = read_rows(source_inputs / "supergpqa.jsonl")
    aime = read_rows(source_inputs / "aime2025.jsonl")
    require(len(old_super) == 26529 and len(aime) == 30, "accepted source population differs")
    examples = read_rows(source_inputs / "supergpqa_examples.jsonl")
    template_path = old_root / "supergpqa/scorer_assets/author_five_shot.yaml"
    template = author_template(template_path)
    confirm_author_cot_examples(template, examples)
    normalized = lambda value: " ".join(unicodedata.normalize("NFKC", value).split())
    exact_tests = {row["problem"] for row in old_super}
    normalized_tests = {normalized(row["problem"]) for row in old_super}
    require(all(ex["problem"] not in exact_tests and normalized(ex["problem"]) not in normalized_tests for ex in examples),
            "author demonstration overlaps an evaluation question")
    revised = [render_supergpqa(row, template) for row in old_super]
    require(all({k: v for k, v in new.items() if k not in {"user_message", "qwen_alignment"}} ==
                {k: v for k, v in old.items() if k != "user_message"}
                for old, new in zip(old_super, revised)), "non-prompt source fields changed")
    rollouts = aime_rollout_identities(aime)
    require(len(rollouts) == len({row["rollout_id"] for row in rollouts}) == 1920, "AIME rollout identities incomplete")
    require(set(Counter(row["identity"] for row in rollouts).values()) == {64}, "per-question AIME coverage differs")
    for example in examples:
        example["selection_status"] = "SELECTED_AUTHOR_5_SHOT_COT_QWEN_EXACT_TEMPLATE_UNVERIFIED"
        example["already_in_user_message"] = True
    inference = output_root / "inference"
    inference.mkdir(parents=True)
    write_rows(inference / "supergpqa_5shot_cot.jsonl", revised)
    write_rows(inference / "supergpqa_5shot_examples.jsonl", examples)
    write_rows(inference / "aime2025_rollout_manifest.jsonl", rollouts)
    shutil.copyfile(template_path, inference / "supergpqa_author_five_shot.yaml")
    shutil.copyfile(proposal_path, inference / "generation_proposal.json")
    base = proposal["base_package_uri"]
    delta = proposal["delta_package_uri"]
    overlay = {"base_package_uri": base, "delta_package_uri": delta,
               "changed_prompt_files": ["supergpqa_5shot_cot.jsonl"],
               "data_membership_or_scorers_changed": False, "inference_ready": False,
               "input_uris": {name: (delta + "inference/supergpqa_5shot_cot.jsonl" if name == "supergpqa"
                                      else base + "inference/" + name + ".jsonl")
                              for name in proposal["datasets"]},
               "scoring_uri": base + "scoring/", "unreported_rollouts_have_no_manifest": True,
               "aime_manifest_uri": delta + "inference/aime2025_rollout_manifest.jsonl"}
    (inference / "source_overlay.json").write_text(json.dumps(overlay, indent=2) + "\n")
    audit = {"status": "PREPARATION_COMPLETE", "supergpqa_n": len(revised),
             "supergpqa_changed_field": "user_message plus explicit alignment metadata only",
             "supergpqa_author_examples": 5, "author_cot_rationales_directly_equal": True,
             "exact_or_normalized_example_test_overlap": 0, "qwen_exact_template_verified": False,
             "aime_questions": 30, "aime_rollouts_per_question": 64, "aime_planned_records_per_future_cell": 1920,
             "unknown_rollout_counts_remain_null": True, "scoring_gold_or_predictions_read": False,
             "base_package_modified": False, "model_or_generation_executed": False}
    (output_root / "preparation_check.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit
