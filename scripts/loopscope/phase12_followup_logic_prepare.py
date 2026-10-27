#!/usr/bin/env python3
"""Project the already downloaded pinned logic sources; never execute verifiers."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import shutil

from tflt.loopscope.phase12_followup_logic import (
    autologi_records, dump_jsonl, literal_constant, load_jsonl, normalized,
    validate_pair, zebra_grid_records, zebra_mc_records,
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def emit_package(root, inputs, scoring, examples, metadata, audit):
    for name in ["inference.jsonl", "scoring.jsonl", "examples.jsonl", "source_metadata.json", "audit.json"]:
        if (root / name).exists():
            raise ValueError("use a fresh source/output directory: " + str(root / name))
    dump_jsonl(root / "inference.jsonl", inputs)
    dump_jsonl(root / "scoring.jsonl", scoring)
    dump_jsonl(root / "examples.jsonl", examples)
    write_json(root / "source_metadata.json", metadata)
    write_json(root / "audit.json", audit)


def prepare_autologi(root):
    inputs, scoring, examples, configs = [], [], [], []
    syntax_errors = []
    for language in ["en", "cn"]:
        native = load_jsonl(root / "raw/github/testing-data" / f"AutoLogi_{language}.jsonl")
        hf = load_jsonl(root / "raw/hf_qzhu" / f"AutoLogi_{language}.jsonl")
        projected, sealed, ex = autologi_records(native, language, hf)
        inputs.extend(projected)
        scoring.extend(sealed)
        examples.extend(ex)
        configs.append({"name": language, "split": "test", "n": len(native),
                        "source_groups": len({r["group_id"] for r in native}),
                        "native_lang_counts": dict(Counter(r["lang"] for r in native))})
        for index, row in enumerate(native):
            for field, program in row["code"].items():
                try:
                    ast.parse(program)
                except SyntaxError as exc:
                    syntax_errors.append({"identity": projected[index]["identity"], "field": field,
                                          "error_type": "SyntaxError", "line": exc.lineno})
    metadata = {"benchmark": "autologi", "n": len(inputs), "configs": configs,
                "sources": [{"repo": "8188zq/AutoLogi", "revision": "d67fda13ab3d950403b32ca2242aee426e54472a",
                             "url": "https://github.com/8188zq/AutoLogi", "role": "canonical testing files and scorer"},
                            {"repo": "qzhu/AutoLogi", "revision": "7ea3583898966b5588a1a379b268ec6dcbf22655",
                             "url": "https://huggingface.co/datasets/qzhu/AutoLogi", "role": "author release, direct prompt/verifier parity and difficulty metadata"}],
                "data_license": "Apache-2.0 declared by author HF card",
                "repository_code_license": "No standalone license file advertised at pinned GitHub root; do not infer from dataset card",
                "identity": "autologi/{en|cn}/{native_idx}; native file order",
                "language_note": "Native lang is retained as lang; normalized_language/language come from official filename. English file incorrectly carries zh_cn in every native record.",
                "prompt": "Exact source prompt; includes native per-item format example explicitly not guaranteed correct; no extra few-shot",
                "fewshot_n": 0, "examples_kind": "per_item_native_format_examples_already_in_prompt",
                "scorer": {"source": "evaluation/eval.py + evaluation/run_code.py at pinned author revision",
                           "criterion": "Any format-valid arrangement satisfying all author constraints; not exact solution text",
                           "parser": "last fenced block, else last complete dict, else last list; ast.literal_eval and author fallbacks",
                           "native_timeout_seconds": 20, "status": "parser_synthetic_verified; native verifier execution pending isolated runtime"},
                "scientific_decisions": ["language-specific vs aggregate reporting", "difficulty/augmentation subgroup reporting", "future model/panel/budget/sampling/statistics"]}
    audit = validate_pair(inputs, scoring)
    audit.update({"source_github_hf_prompt_verifier_parity": True, "configs": configs,
                  "static_verifier_syntax_errors": syntax_errors,
                  "verifier_programs_executed": False,
                  "example_overlap": "Native per-item legal-format examples are part of the problem, not independent solved demonstrations. No additional few-shot questions were added."})
    emit_package(root, inputs, scoring, examples, metadata, audit)
    assets = root / "scorer_assets"
    assets.mkdir()
    for name in ["eval.py", "run_code.py"]:
        shutil.copyfile(root / "raw/github/evaluation" / name, assets / ("author_" + name))
    (assets / "requirements.txt").write_text("# Native evaluation wrapper; parser/adapter itself uses stdlib only.\ntqdm==4.67.1\n")
    write_json(assets / "run_spec.json", {
        "source_revision": metadata["sources"][0]["revision"], "python": "3.12.14",
        "known_author_behavior": "inputs_check plus all constraint_list functions; stdout stripped exactly True/true",
        "timeout_seconds": 20, "proposed_outer_wall_seconds": 25,
        "isolation_required": {"network": "none", "credentials": "none", "filesystem": "read-only root; fresh per-task ephemeral workdir; no host write mount",
                               "cpu": 1, "memory_limit_mib": 1024, "termination": "kill task process tree/container on outer timeout"},
        "host_execution": "NOT_PERFORMED; author run_code.py alone is subprocess isolation, not a sufficient sandbox",
        "failure_classes": ["extraction_failed", "inputs_check_failed", "constraint_failed", "verifier_error", "execution_timeout", "sandbox_unavailable"],
        "denominator": "retain every native identity; no deletion of errors or hard puzzles"})
    write_json(assets / "synthetic_cases.json", {"synthetic_only": True,
               "cases": [{"completion": "```json\n[\"Alpha\",\"Beta\"]\n```", "expected_literal": ["Alpha", "Beta"]},
                         {"completion": "No arrangement", "expected_status": "extraction_failed"}],
               "native_programs_tested": False})
    return metadata, audit


def prepare_zebra(root):
    import pyarrow.parquet as pq
    public = root / "raw/allenai_ZebraLogicBench"
    sealed = root / "raw/WildEval_ZebraLogic"
    reference = root / "raw/ZeroEval"
    read = lambda p: pq.read_table(p).to_pylist()
    pg, sg = read(public / "grid_mode/test-00000-of-00001.parquet"), read(sealed / "grid_mode/test-00000-of-00001.parquet")
    legacy = read(sealed / "test-00000-of-00001.parquet")
    if sg != legacy:
        raise ValueError("author top-level/grid aliases differ")
    template = literal_constant(reference / "src/templates/ZEBRA_GRID.py", "ZEBRA_GRID")
    inputs, scoring = zebra_grid_records(pg, sg, template)
    example = template.split("# Example Puzzle", 1)[1].split("## Answer to the Example Puzzle", 1)[0].strip()
    answer = template.split("## Answer to the Example Puzzle", 1)[1].split("# Puzzle to Solve", 1)[0].strip()
    examples = [{"identity": "zebralogic/author-demo/3house2attribute", "kind": "native_solved_demonstration",
                 "problem": example, "answer_text": answer, "already_in_user_message": True}]
    overlap = {"exact": [r["identity"] for r in inputs if r["problem"] == example],
               "nfkc_whitespace": [r["identity"] for r in inputs if normalized(r["problem"]) == normalized(example)]}
    sizes = dict(sorted(Counter(r["size"] for r in inputs).items()))
    metadata = {"benchmark": "zebralogic", "n": len(inputs), "config": "grid_mode", "split": "test", "language": "en",
                "size_counts": sizes,
                "sources": [{"repo": "allenai/ZebraLogicBench", "revision": "2f94a445d7079f20146f5443e2606049de8543e0",
                             "url": "https://huggingface.co/datasets/allenai/ZebraLogicBench", "role": "public puzzles and blank output shape"},
                            {"repo": "WildEval/ZebraLogic", "revision": "0a473f5a0054835754ed156d5a79c6ce27178bb1",
                             "url": "https://huggingface.co/datasets/WildEval/ZebraLogic", "role": "author currently public complete scoring release"},
                            {"repo": "WildEval/ZeroEval", "revision": "8c1485edf12c6efb5f69135a562927c5ad484059",
                             "url": "https://github.com/WildEval/ZeroEval", "role": "author prompt/extraction/grid metric source"}],
                "data_license": "No license field in either pinned dataset card/API tags; not inferred from third-party catalog",
                "scorer_code_license": "Apache-2.0 in pinned ZeroEval LICENSE",
                "access": "Anonymous public source; gated=false; no hidden/restricted endpoint bypass",
                "identity": "zebralogic/grid_mode/{native_id}; native file order",
                "prompt": "Exact author ZEBRA_GRID template; one native solved demo; blank answer structure from public placeholder data only",
                "fewshot_n": 1,
                "scorer": {"parser": "author extract_last_complete_json; solution mapping of House N to column values",
                           "primary_metric": "full puzzle accuracy (all cells correct)", "secondary_metric": "cell accuracy",
                           "normalization": "author lower().strip(); list-valued cells use first element",
                           "status": "synthetic JSON/cell metric verified; no model outcomes or test scoring"},
                "auxiliary": {"path": "auxiliary_mc/", "config": "mc_mode", "n": 3259,
                              "pooling": "Do not pool into 4259 independent puzzles or automatically infer both configs"},
                "report_equivalence": "Qwen3 original reported Zebra numbers not established as exactly this source/metric; 4B original is not Instruct2507"}
    audit = validate_pair(inputs, scoring)
    audit.update({"all_public_placeholder_cells_blank": True, "all_gold_grid_rows_present": True,
                  "author_legacy_grid_alias_direct_equal": True, "example_test_overlap": overlap,
                  "size_counts": sizes, "solutions_executed_as_code": False})
    emit_package(root, inputs, scoring, examples, metadata, audit)
    auxiliary = root / "auxiliary_mc"
    auxiliary.mkdir()
    pm, sm = read(public / "mc_mode/test-00000-of-00001.parquet"), read(sealed / "mc_mode/test-00000-of-00001.parquet")
    mc_template = literal_constant(reference / "src/templates/MCQA.py", "MCQA")
    mi, ms = zebra_mc_records(pm, sm, mc_template)
    mc_meta = {"benchmark": "zebralogic_mc_auxiliary", "n": len(mi), "config": "mc_mode", "split": "test",
               "sources": metadata["sources"], "data_license": metadata["data_license"],
               "prompt": "Author generic MCQA template with native puzzle plus native query; not author's canonical zebra-grid path",
               "scorer": {"proposal": "last explicit JSON answer field gives a legal choice letter; native text target maps through the same complete source choices to a unique option identity; no letter-versus-text comparison",
                          "status": "specification only; auxiliary scoring adapter not integrated"},
               "identity_namespace": "zebralogic/mc_mode/{native_id}", "fewshot_n": 0,
               "independence": "MC questions are derived views of puzzles; not independent extra grid puzzles"}
    emit_package(auxiliary, mi, ms, [], mc_meta, validate_pair(mi, ms))
    assets = root / "scorer_assets"
    assets.mkdir()
    for p in ["src/evaluation/zebra_grid_eval.py", "src/evaluation/eval_utils.py", "src/_TEMPLATES.py",
              "src/templates/ZEBRA_GRID.py", "src/templates/MCQA.py", "LICENSE"]:
        target = assets / p
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference / p, target)
    write_json(assets / "run_spec.json", {"source_revision": metadata["sources"][2]["revision"],
               "python": "3.12.14", "runtime_dependencies": "stdlib json for extracted parser/cell adapter; full upstream CLI unused",
               "source_parquet_preparation_dependency": "pyarrow==23.0.1",
               "proposed_per_record_wall_timeout_seconds": 5,
               "sampling": "No best-of-n, reward ranking, or majority selection is authorized; future single/multi-sample protocol must be frozen separately",
               "gold_loading": "only scoring stage; identity join with separate scoring.jsonl",
               "failure_classes": ["no_complete_json", "missing_solution", "malformed_cell", "missing_cell", "timeout"],
               "denominator": "1000 grid puzzles preserved; all-cells correctness is primary"})
    write_json(assets / "synthetic_cases.json", {"synthetic_only": True,
               "gold": {"header": ["House", "Name"], "rows": [["1", "Alpha"], ["2", "Beta"]]},
               "correct_completion": '{"solution":{"House 1":{"Name":"alpha"},"House 2":{"Name":" BETA "}}}',
               "incorrect_completion": '{"solution":{"House 1":{"Name":"alpha"},"House 2":{"Name":"wrong"}}}'})
    return metadata, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    for name, fn in [("autologi", prepare_autologi), ("zebralogic", prepare_zebra)]:
        metadata, audit = fn(root / name)
        print(json.dumps({"benchmark": name, "n": metadata["n"], "identity_unique": audit["unique_identity"]}))


if __name__ == "__main__":
    main()
