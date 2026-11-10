#!/usr/bin/env python3
"""Prepare the gold-blind Gate I panel; tokenize only in the cloud runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tflt.loopscope.phase11_data import (
    MMLU_REVISION, MMLU_SAFE_COLUMNS, native_mmlu_indices, option_labels,
    render_generation_prompt, selected_mmlu_demonstrations,
)

SEED = 20261110
DATASET = "TIGER-Lab/MMLU-Pro"


def read_projected(path, columns):
    import pyarrow.parquet as parquet
    # Projection happens inside Arrow, before rows are materialized in Python.
    return parquet.read_table(path, columns=list(columns)).to_pylist()


def sample_indices(targets):
    import numpy as np
    by_category = {}
    for index, row in enumerate(targets):
        by_category.setdefault(row["category"], []).append(index)
    rng = np.random.Generator(np.random.PCG64(SEED))
    domains, selected = [], []
    for category in sorted(by_category):
        members = by_category[category]
        # Exact integer form of floor(N * 0.10 + 0.5), including x.5 ties.
        count = (len(members) + 5) // 10
        chosen = sorted(int(i) for i in rng.choice(members, size=count, replace=False))
        domains.append({"category": category, "population": len(members),
                        "sample_count": count, "source_indices": chosen})
        selected.extend(chosen)
    return sorted(selected), domains


def make_panel(targets, validation, source):
    if source["revision"] != MMLU_REVISION or source["split"] != "test":
        raise ValueError("test source differs from frozen revision/split")
    if source["validation"]["revision"] != MMLU_REVISION:
        raise ValueError("validation revision differs from frozen revision")
    if len(targets) != source["count"] or len(validation) != source["validation"]["count"]:
        raise ValueError("source row count differs from binding")
    selection = native_mmlu_indices(validation)
    if selection != source["demonstration_indices"]:
        raise ValueError("validation demonstration order differs from historical binding")
    demos = selected_mmlu_demonstrations(validation, selection, MMLU_REVISION)
    if set(demos) != {row["category"] for row in targets}:
        raise ValueError("test and validation categories differ")
    indices, domains = sample_indices(targets)
    rows = []
    for index in indices:
        target = targets[index]
        category = target["category"]
        choices = list(target["options"])
        identity = f"{DATASET}@{MMLU_REVISION}:test:{index}:{target['question_id']}"
        rows.append({
            "identity": identity, "sample_id": identity, "task": "mmlu_pro", "split": "test",
            "source_index": index, "source_id": target["question_id"],
            "question_id": target["question_id"], "subject": category, "category": category,
            "question": target["question"], "choices": choices, "options": choices,
            "choice_labels": option_labels(choices),
            "fewshot_sample_ids": [demo["identity"] for demo in demos[category]],
            "user_message": render_generation_prompt(target, demos[category]),
            "target_gold_loaded": False,
        })
    manifest = {
        "schema_version": "loopscope.phase13.mmlupro10.panel.v1",
        "dataset": DATASET, "dataset_revision": MMLU_REVISION, "split": "test",
        "seed": SEED, "rng": "numpy.Generator(PCG64)", "fraction": "0.10",
        "rounding": "half_up: (population + 5) // 10",
        "category_order": "lexicographically sorted",
        "population_order": "canonical parquet source row order",
        "selection": "one shared generator; choice without replacement per category",
        "panel_order": "canonical source row order",
        "population": len(targets), "sample_count": len(rows), "domain_count": len(domains),
        "domains": domains, "identities": [row["identity"] for row in rows],
        "target_columns_projected_at_read": list(MMLU_SAFE_COLUMNS),
        "validation_columns_projected_at_read": list(MMLU_SAFE_COLUMNS) + ["cot_content", "answer"],
        "demonstration_indices": selection,
        "demonstration_identities": {key: [d["identity"] for d in value] for key, value in demos.items()},
        "renderer": "tflt.loopscope.phase11_data.render_generation_prompt",
        "target_gold_loaded": False, "tokenization": "deferred to cloud native chat template",
    }
    return rows, manifest


def prepare(args):
    binding = json.loads(args.binding.read_text(encoding="utf-8"))
    source = binding["tasks"]["mmlu_pro"]
    if source["count"] != 12032 or source["validation"]["count"] != 70:
        raise ValueError("Gate I requires the complete 12032/70 source populations")
    targets = read_projected(args.test_source, MMLU_SAFE_COLUMNS)
    validation = read_projected(args.validation_source, MMLU_SAFE_COLUMNS + ("cot_content", "answer"))
    rows, manifest = make_panel(targets, validation, source)
    if manifest["domain_count"] != 14:
        raise ValueError("Gate I requires exactly 14 domains")
    manifest["source_files"] = {"test": str(args.test_source), "validation": str(args.validation_source)}
    manifest["source_urls"] = {"test": source["source_urls"], "validation": source["validation"]["source_urls"]}
    manifest["binding_file"] = str(args.binding)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "panel.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "sampling_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(rows), "domain_count": len(manifest["domains"]),
                      "output_dir": str(args.output_dir), "target_gold_loaded": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--test-source", type=Path, required=True)
    parser.add_argument("--validation-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
