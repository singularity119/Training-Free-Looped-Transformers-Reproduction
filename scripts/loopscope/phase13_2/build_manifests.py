#!/usr/bin/env python3
"""Build Phase 13-2 from frozen local sources without reading scoring files."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from tflt.loopscope.phase11_data import MMLU_REVISION, MMLU_SAFE_COLUMNS, render_generation_prompt
from tflt.loopscope.phase12_data import LOGIQA_INSTRUCTION
from tflt.loopscope.phase13_gpqa_retest import PROMPT as GPQA_PROMPT
from tflt.loopscope.phase13_2.data import (
    BBH_TASKS, SEED, canonical, question_key, select_bbh, select_logiqa, split_gpqa, verify_manifests,
)

LOGIQA_REVISION = "955e1d3df6c59d9bfb44d9913da1e1a27ec14e18"
BBH_REVISION = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
GPQA_REVISION = "56686c06f5e19865c153de0fdb11be3890014df7"


def read_jsonl(path):
    # JSONL is delimited by LF. Native question strings may contain U+2028,
    # which str.splitlines() incorrectly treats as a record boundary.
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def clean(row, benchmark, stratum, split, revision):
    keys = ("identity", "source_index", "source_id", "question", "choices", "options",
            "choice_labels", "answer_spec", "user_message", "fewshot_sample_ids", "task")
    result = {key: row[key] for key in keys if key in row}
    result.update(benchmark=benchmark, stratum=stratum, split=split, source_revision=revision,
                  target_gold_loaded=False)
    result.setdefault("fewshot_sample_ids", [])
    return result


def build(repo, logiqa_dev):
    import numpy as np
    import pyarrow.parquet as pq

    paths = {
        "mmlu_formal": repo / ".planning/phase13/mmlupro10_20261110/panel_20261110/panel.jsonl",
        "mmlu_validation": repo / ".planning/phase13/mmlupro10_20261110/source_20261110/validation.parquet",
        "mmlu_test": repo / ".planning/phase13/mmlupro10_20261110/source_20261110/test.parquet",
        "gpqa_pool": repo / ".planning/phase13/gpqa_retest_20261104/full/20261104T092300Z_r2/package/inputs/instruct-pool.json",
        "historical_panel": repo / ".planning/phase13/gate_a/panel.jsonl",
        "phase12_inputs": repo.parent / "资产/数据/phase12/gate_a_20261026T0910Z/package/inference",
        "logiqa_dev": logiqa_dev,
    }
    rng = np.random.Generator(np.random.PCG64(SEED))
    calibration, formal = [], []
    # Only demonstration preparation reads validation answer/CoT columns. Each
    # target dictionary is explicitly projected, then omitted before rendering.
    validation = pq.read_table(paths["mmlu_validation"],
        columns=list(MMLU_SAFE_COLUMNS) + ["cot_content", "answer"]).to_pylist()
    if len(validation) != 70 or set(Counter(r["category"] for r in validation).values()) != {5}:
        raise ValueError("MMLU validation must have 14 strata of five")
    for i, row in enumerate(validation):
        target = {key: row[key] for key in MMLU_SAFE_COLUMNS}
        identity = f"TIGER-Lab/MMLU-Pro@{MMLU_REVISION}:validation:{i}:{row['question_id']}"
        demos = [(j, d) for j, d in enumerate(validation) if j != i and d["category"] == row["category"]]
        if len(demos) != 4 or any(question_key(target) == question_key(d) for _, d in demos):
            raise ValueError("MMLU leave-one-out demonstration exclusion failed")
        target.update(identity=identity, source_index=i, source_id=row["question_id"], task="mmlu_pro",
            user_message=render_generation_prompt(target, [d for _, d in demos]),
            fewshot_sample_ids=[f"TIGER-Lab/MMLU-Pro@{MMLU_REVISION}:validation:{j}:{d['question_id']}" for j, d in demos])
        calibration.append(clean(target, "mmlu_pro", row["category"], "validation", MMLU_REVISION))
    mmlu_test = pq.read_table(paths["mmlu_test"], columns=list(MMLU_SAFE_COLUMNS)).to_pylist()
    if len(mmlu_test) != 12032:
        raise ValueError("MMLU official test population differs")
    for row in read_jsonl(paths["mmlu_formal"]):
        if len(row["fewshot_sample_ids"]) != 5:
            raise ValueError("formal MMLU must retain original five demonstrations")
        source = mmlu_test[row["source_index"]]
        if question_key(source) != question_key(row) or source["question_id"] != row["source_id"]:
            raise ValueError("formal MMLU identity/content differs from pinned parquet")
        formal.append(clean(row, "mmlu_pro", row["category"], "test", MMLU_REVISION))

    gpqa = json.loads(paths["gpqa_pool"].read_text())
    if gpqa["dataset_revision"] != GPQA_REVISION or gpqa["target_gold_loaded"] is not False:
        raise ValueError("GPQA gold-free source revision differs")
    gpqa_rows = []
    for row in gpqa["rows"]:
        item = clean(row, "gpqa_main", "gpqa_main", "main_csv", GPQA_REVISION)
        item["user_message"] = GPQA_PROMPT.format(question=row["question"],
            **dict(zip(("option_A", "option_B", "option_C", "option_D"), row["choices"])))
        gpqa_rows.append(item)
    gpqa_cal, gpqa_formal, gpqa_draws = split_gpqa(gpqa_rows, rng)
    calibration.extend(dict(r, calibration_origin="test-derived") for r in gpqa_cal)
    formal.extend(gpqa_formal)

    old_panel = read_jsonl(paths["historical_panel"])
    selected_ids = {r["identity"] for r in old_panel if r["stratum"] != "gpqa_main"}
    package = paths["phase12_inputs"]
    metadata = json.loads((package / "metadata.json").read_text())
    if (metadata["sources"]["logiqa"]["revision"] != LOGIQA_REVISION
            or metadata["sources"]["bbh"]["revision"] != BBH_REVISION):
        raise ValueError("historical input source revisions differ")
    logiqa_rows = read_jsonl(package / "logiqa2.jsonl")
    formal.extend(clean(r, "logiqa2", "logiqa2", "test", LOGIQA_REVISION)
                  for r in logiqa_rows if r["identity"] in selected_ids)
    # Ignore target answer while parsing source JSON. Never include it in records.
    dev = [{k: r[k] for k in ("id", "text", "question", "options")}
           for r in read_jsonl(logiqa_dev)]
    if len(dev) != 1569 or any(len(r["options"]) != 4 for r in dev):
        raise ValueError("pinned official English MRC dev must have 1569 four-option rows")
    dev_inputs = []
    for i, row in enumerate(dev):
        question = row["text"] + "\n\n" + row["question"]
        choices = "\n".join(f"({label}) {text}" for label, text in zip("ABCD", row["options"]))
        item = dict(identity=f"logiqa2/dev/{row['id']}/row-{i:04d}", source_index=i,
            source_id=row["id"], question=question, options=row["options"], task="logiqa2",
            answer_spec={"kind": "choice", "labels": list("ABCD")},
            user_message=LOGIQA_INSTRUCTION + "\n\n" + question + "\n\n" + choices)
        dev_inputs.append(clean(item, "logiqa2", "logiqa2", "dev", LOGIQA_REVISION))
    logiqa_cal, logiqa_sampling = select_logiqa(dev_inputs,
        [r for r in formal if r["benchmark"] == "logiqa2"])
    calibration.extend(logiqa_cal)

    bbh_rows = [clean(r, "bbh", r["task"], "bbh_native_file", BBH_REVISION)
                for r in read_jsonl(package / "bbh.jsonl") if r["task"] in BBH_TASKS]
    demos = {r["task"]: r["examples"] for r in read_jsonl(package / "bbh_fewshot.jsonl")
             if r["task"] in BBH_TASKS}
    for row in bbh_rows:
        row["fewshot_sample_ids"] = [f"bbh/cot-prompts/{row['task']}/{i}" for i in range(3)]
    bbh_formal = [r for r in bbh_rows if r["identity"] in selected_ids]
    bbh_cal, bbh_sampling = select_bbh(bbh_rows, bbh_formal, demos, rng)
    calibration.extend(dict(r, calibration_origin="test-derived-outside-old-panel") for r in bbh_cal)
    formal.extend(bbh_formal)
    calibration = canonical(calibration)
    # Preserve historical source order within each formal benchmark.
    expected_cal = {"mmlu_pro": 70, "logiqa2": 256, "gpqa_main": 20, "bbh": 20}
    if not dev:
        raise ValueError("official LogiQA dev is empty")
    report = verify_manifests(calibration, formal, expected_cal,
        {"mmlu_pro": 1203, "logiqa2": 256, "gpqa_main": 428, "bbh": 256})
    report.update(schema="loopscope.phase13_2.membership.v1", seed=SEED,
        rng="numpy.Generator(PCG64)", numpy_version=np.__version__,
        sampling_order=["gpqa_main", *BBH_TASKS], population_order="identity string lexical",
        gpqa_draw_order=gpqa_draws, bbh_sampling=bbh_sampling,
        logiqa_sampling=logiqa_sampling, probe_positions_share_calibration_identities=True,
        calibration_order="identity string lexical", formal_order="old per-benchmark source order",
        sources={k: str(p.resolve()) for k, p in paths.items()},
        source_revisions={"mmlu_pro": MMLU_REVISION, "gpqa_main": GPQA_REVISION,
                          "logiqa2": LOGIQA_REVISION, "bbh": BBH_REVISION},
        source_urls={
            "mmlu_validation": f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{MMLU_REVISION}/data/validation-00000-of-00001.parquet",
            "mmlu_test": f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{MMLU_REVISION}/data/test-00000-of-00001.parquet",
            "gpqa": f"https://github.com/idavidrein/gpqa/blob/{GPQA_REVISION}/dataset.zip",
            "logiqa": f"https://github.com/csitfun/LogiQA2.0/tree/{LOGIQA_REVISION}/logiqa/DATA/LOGIQA",
            "bbh": f"https://github.com/suzgunmirac/BIG-Bench-Hard/tree/{BBH_REVISION}"},
        logiqa_dev_url=f"https://github.com/csitfun/LogiQA2.0/blob/{LOGIQA_REVISION}/logiqa/DATA/LOGIQA/dev.txt",
        logiqa_dev_native_id_count=len({r["id"] for r in dev}),
        logiqa_dev_identity_policy="preserve all 1569 rows; native id plus source row distinguishes repeated native IDs",
        mmlu_prompt_difference="calibration: same-domain leave-one-out 4-shot; formal: unchanged 5-shot",
        target_answers_in_runtime_records=False, validation_answers_used_only_as_other_question_demos=True,
        strata={"mmlu_pro": sorted({r["category"] for r in validation}), "bbh": list(BBH_TASKS),
                "gpqa_main": ["gpqa_main"], "logiqa2": ["logiqa2"]},
        historical_formal_identity_preserved={"mmlu_pro": True, "logiqa2": True, "bbh": True},
        gpqa_comparison="compare historical predictions only on remaining identical 428 identities")
    return calibration, formal, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--logiqa-dev", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--verify-dir", type=Path)
    args = parser.parse_args()
    if args.verify_dir:
        result = verify_manifests(read_jsonl(args.verify_dir / "calibration.jsonl"),
            read_jsonl(args.verify_dir / "formal.jsonl"),
            {"mmlu_pro": 70, "logiqa2": 256, "gpqa_main": 20, "bbh": 20},
            {"mmlu_pro": 1203, "logiqa2": 256, "gpqa_main": 428, "bbh": 256})
        print(json.dumps(result))
        return
    if args.logiqa_dev is None:
        parser.error("--logiqa-dev is required when building")
    calibration, formal, report = build(args.repo.resolve(), args.logiqa_dev.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in (("calibration", calibration), ("formal", formal)):
        with (args.output_dir / f"{name}.jsonl").open("x") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "membership.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "calibration": len(calibration),
                      "formal": len(formal), "verified": True}))


if __name__ == "__main__":
    main()
