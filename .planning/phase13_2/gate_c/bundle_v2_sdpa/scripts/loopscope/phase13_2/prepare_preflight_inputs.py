#!/usr/bin/env python3
"""Prepare prompt-only short/long representatives; never run a model forward."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


EXPECTED_COUNTS = {"bbh": 20, "gpqa_main": 20, "logiqa2": 256, "mmlu_pro": 70}
FORBIDDEN_FIELDS = {"gold", "gold_letter", "answer", "target", "correct", "score",
                    "cot_content", "input_ids", "prompt", "rendered_prompt"}
COPY_FIELDS = ("identity", "benchmark", "task", "stratum", "split", "source_id",
               "source_index", "source_revision", "calibration_origin",
               "fewshot_sample_ids", "answer_spec", "choice_labels", "user_message")
RENDER_SETTINGS = {"tokenize": True, "add_generation_prompt": True,
                   "enable_thinking": False, "return_dict": False}


def measure_rows(rows, tokenizer):
    """Return a small safe projection and actual freshly rendered token lengths."""
    identities = [row["identity"] for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate calibration identity")
    measured = []
    for row in sorted(rows, key=lambda item: item["identity"]):
        if FORBIDDEN_FIELDS.intersection(row) or row.get("target_gold_loaded") is not False:
            raise ValueError(f"non-prompt-only calibration record: {row['identity']}")
        if not isinstance(row.get("user_message"), str) or not row["user_message"]:
            raise ValueError("missing user_message")
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["user_message"]}], **RENDER_SETTINGS)
        if not tokens or not all(isinstance(token, int) for token in tokens):
            raise ValueError("expected one unpadded token ID list")
        result = {key: row[key] for key in COPY_FIELDS if key in row}
        result.update(prompt_tokens=len(tokens), target_gold_loaded=False)
        # GPQA calls its option list `choices`; preserve its supplied labels.
        options = row.get("options", row.get("choices", []))
        result["option_count"] = len(options)
        spec = row.get("answer_spec", {})
        if row.get("choice_labels"):
            result["allowed_letters"] = "".join(row["choice_labels"])
        elif options:
            result["allowed_letters"] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(options)]
        elif spec.get("kind") == "choice":
            # BBH embeds its choices in the prompt and supplies only their labels.
            result["allowed_letters"] = "".join(spec["labels"])
        elif spec.get("kind") == "native_choice":
            result["option_count"] = len(spec["options"])
            result["allowed_letters"] = "".join(item["label"] for item in spec["options"])
        # Boolean/literal tasks retain the original answer_spec without letters.
        measured.append(result)
    return measured


def length_stats(rows):
    values = sorted(row["prompt_tokens"] for row in rows)
    if not values:
        raise ValueError("empty benchmark")
    # Nearest-rank empirical quantiles: no interpolation to nonexistent lengths.
    return {"count": len(values), "min": values[0], "max": values[-1],
            "mean": sum(values) / len(values),
            **{f"p{int(q * 100)}": values[math.ceil(q * len(values)) - 1]
               for q in (0.5, 0.9, 0.95, 0.99)}}


def select_representatives(measured):
    buckets = defaultdict(list)
    for row in measured:
        buckets[row["benchmark"]].append(row)
    selected = {}
    for benchmark in sorted(buckets):
        rows = buckets[benchmark]
        # Equal-length ties choose the lexicographically smallest identity.
        for role, key in (("shortest", lambda r: (r["prompt_tokens"], r["identity"])),
                          ("longest", lambda r: (-r["prompt_tokens"], r["identity"]))):
            row = min(rows, key=key)
            selected.setdefault(row["identity"], {**row, "selection_roles": []})[
                "selection_roles"].append(role)
    return [selected[key] for key in sorted(selected)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    with args.calibration.open(encoding="utf-8") as handle:
        # Iterate LF-delimited records, preserving embedded U+2028 in questions.
        rows = [json.loads(line) for line in handle if line.strip()]
    if dict(Counter(row["benchmark"] for row in rows)) != EXPECTED_COUNTS:
        raise ValueError("expected the frozen 366-row calibration manifest")
    import transformers
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if tokenizer.eos_token_id != 248046 or tokenizer.pad_token_id != 248044:
        raise ValueError("tokenizer differs from frozen EOS/pad binding")
    measured = measure_rows(rows, tokenizer)
    representatives = select_representatives(measured)
    summary = {
        "kind": "prompt_only_calibration_length_measurement",
        "calibration_source": str(args.calibration.resolve()),
        "tokenizer_source": str(args.tokenizer.resolve()),
        "transformers_version": transformers.__version__,
        "render_settings": RENDER_SETTINGS,
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
        "target_gold_loaded": False, "model_forward_executed": False,
        "quantile_method": "nearest rank: sorted[ceil(q*n)-1]",
        "selection_rule": "shortest and longest per benchmark; ties use smallest identity",
        "global": length_stats(measured),
        "by_benchmark": {benchmark: length_stats([row for row in measured
                           if row["benchmark"] == benchmark])
                         for benchmark in sorted(EXPECTED_COUNTS)},
        "representative_count": len(representatives),
        "representatives": [{key: row[key] for key in
                             ("identity", "benchmark", "prompt_tokens", "selection_roles")}
                            for row in representatives],
        "resource_limitations": [
            "Lengths cover calibration prompts only; formal prompts were not opened.",
            "No GPU, activations, generation lengths, cache growth or throughput measured.",
            "Finite decode preflight cannot establish an 8192-token generation memory bound.",
            "Do not infer formal worker packing from these token lengths alone.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, records in (("representatives.jsonl", representatives),
                          ("prompt_lengths.jsonl", [{key: row[key] for key in
                            ("identity", "benchmark", "stratum", "prompt_tokens")}
                            for row in measured])):
        with (args.output_dir / name).open("x", encoding="utf-8") as handle:
            for row in records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"output_dir": str(args.output_dir), "global": summary["global"],
                      "by_benchmark": summary["by_benchmark"],
                      "representative_count": len(representatives)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
