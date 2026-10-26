"""Phase 12 frozen cells, gold-free tokenizer projection, sharding and sealing.

Acquisition and sealing never read gold. Explicit scoring is a separate command
and is admitted only after all three benchmark seals have been closed.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "UNVERIFIED_OSS_COPY"
SEED = 20261026
MAX_NEW_TOKENS = 8192
MAX_LENGTH = 262144
EOS_IDS = [151645, 151643]
CELLS = ("native", "loop_k2", "current_t_k2_l05", "loop_k3", "fixed_t0_k3_l09")
BENCHMARKS = ("logiqa2", "math500", "bbh")
COUNTS = {"logiqa2": 1572, "math500": 500, "bbh": 6511}
SAMPLING = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "use_cache": True}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selected_cells():
    base = {"model": MODEL, "revision": REVISION, "tokenizer_revision": REVISION,
            "phase": 12, "dtype": "bfloat16", "batch_size": 1,
            "strategy": "damped_euler", "iteration_mode": "block", "alpha": 1.0,
            "beta": 0.0, "cache_strategy": "first", "decode_mode": "full", "rank": 1,
            "direction_fit_scope": "own_prefill_prompt", "decode_direction_source": "frozen_prefill_bank",
            "max_new_tokens": MAX_NEW_TOKENS, "max_length": MAX_LENGTH,
            "eos_token_id": list(EOS_IDS), "sampling": dict(SAMPLING), "prompt_mode": "cot"}
    result = {}
    recipes = (("Native", None, None, 0.0), ("Loop", 2, None, 0.0),
               ("Online", 2, "current_t", 0.5), ("Loop", 3, None, 0.0),
               ("Online", 3, "fixed_t0", 0.9))
    for key, (arm, k, policy, strength) in zip(CELLS, recipes):
        result[key] = dict(copy.deepcopy(base), cell_id="phase12-" + key, cell_key=key,
                           arm=arm, k=k, window=None if k is None else [15, 18],
                           boundaries=None if k is None else [15, 19], direction_policy=policy,
                           strength=strength, intervention_mode="spectral" if arm == "Online" else None,
                           damping_scope="full" if arm == "Online" else "none")
    return result


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_inputs(inference_dir, *, formal=True):
    """Read only the three named inference files; never recurse a package root."""
    root = Path(inference_dir)
    rows = [row for benchmark in BENCHMARKS for row in read_jsonl(root / (benchmark + ".jsonl"))]
    validate_inputs(rows, formal=formal)
    return [dict(row, canonical_index=index) for index, row in enumerate(rows)]


def validate_inputs(rows, *, formal=True):
    require(bool(rows), "empty input population")
    identities = [row["identity"] for row in rows]
    require(len(identities) == len(set(identities)), "input identity collision")
    for index, row in enumerate(rows):
        require(not {"target", "gold", "answer", "solution", "correct", "score"}.intersection(row),
                "gold or outcome field in inference input")
        require(row["benchmark"] in BENCHMARKS and isinstance(row["user_message"], str), "invalid inference record")
        require(row.get("canonical_index", index) == index, "canonical input order differs")
    if formal:
        require(dict(Counter(row["benchmark"] for row in rows)) == COUNTS, "formal benchmark counts differ")
        require(len({row["task"] for row in rows if row["benchmark"] == "bbh"}) == 27,
                "formal BBH task count differs")
    return rows


def actual_seed(canonical_index):
    require(type(canonical_index) is int and canonical_index >= 0, "invalid canonical index")
    return SEED + canonical_index


def prepare_row(row, tokenizer):
    messages = [{"role": "user", "content": row["user_message"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    require(tokenizer.encode(prompt, add_special_tokens=False) == ids, "native chat text/token projections differ")
    require(len(ids) + MAX_NEW_TOKENS <= MAX_LENGTH, "input plus 8192 exceeds native context")
    return dict(row, prompt=prompt, input_ids=ids, prompt_token_length=len(ids))


def _length_summary(values):
    values = sorted(values)
    require(bool(values), "no tokenizer lengths")
    def percentile(q):
        position = (len(values) - 1) * q
        low = int(position)
        return values[low] + (position - low) * (values[min(low + 1, len(values) - 1)] - values[low])
    return {"n": len(values), "min": values[0], "max": values[-1],
            "mean": sum(values) / len(values), "p50": percentile(.5),
            "p90": percentile(.9), "p95": percentile(.95), "p99": percentile(.99)}


def validate_tokenizer(rows, tokenizer, *, tokenizer_source):
    """Perform complete untruncated template projection without model forward."""
    lengths = {benchmark: [] for benchmark in BENCHMARKS}
    for row in rows:
        prepared = prepare_row(row, tokenizer)
        lengths[row["benchmark"]].append(prepared["prompt_token_length"])
    return {"schema": "loopscope.phase12.tokenizer_validation.v1", "target_gold_loaded": False,
            "model_forward_performed": False, "model": MODEL, "revision": REVISION,
            "tokenizer_source": tokenizer_source, "chat_template": tokenizer.chat_template,
            "single_user_role": True, "add_generation_prompt": True, "input_truncation": False,
            "max_new_tokens": MAX_NEW_TOKENS, "max_length": MAX_LENGTH,
            "five_cell_input_identity": "one prepared input shared by all five cells",
            "lengths": {key: _length_summary(value) for key, value in lengths.items() if value},
            "total_n": len(rows), "all_input_plus_8192_within_capacity": True}


def assignments(rows, world_size=16):
    require(type(world_size) is int and world_size > 0, "invalid world size")
    return [{"cell_key": cell, "identity": row["identity"],
             "canonical_index": row.get("canonical_index", index), "benchmark": row["benchmark"],
             "rank": (row.get("canonical_index", index) * len(CELLS) + cell_index) % world_size,
             "seed": actual_seed(row.get("canonical_index", index))}
            for index, row in enumerate(rows) for cell_index, cell in enumerate(CELLS)]


def shard_summary(rows, world_size=16):
    all_rows = assignments(rows, world_size)
    pairs = {(row["identity"], row["cell_key"]) for row in all_rows}
    require(len(pairs) == len(rows) * len(CELLS), "configuration population repeats")
    counts = Counter(row["rank"] for row in all_rows)
    return {"configuration_samples": len(all_rows), "unique_configuration_samples": len(pairs),
            "world_size": world_size, "rank_counts": {str(rank): counts[rank] for rank in range(world_size)},
            "complete_disjoint": True, "rank_rule": "(canonical_index*5+cell_index)%world_size",
            "seed_rule": "20261026+canonical_index; same seed for all five cells"}


def merge_and_seal(inputs, record_paths, output_dir, *, formal=True, benchmark=None):
    """Close all raw/extracted records before producing benchmark and phase seals.

    An engineering failure must have an explicit record (raw_completion=None,
    extraction status=engineering_failure); it stays in the population. Absent
    records are rejected rather than silently dropping hard or failed examples.
    """
    validate_inputs(inputs, formal=formal)
    require(benchmark is None or benchmark in BENCHMARKS, "unknown benchmark")
    selected_inputs = [row for row in inputs if benchmark is None or row["benchmark"] == benchmark]
    expected = {(row["identity"], cell) for row in selected_inputs for cell in CELLS}
    by_key = {}
    for path in record_paths:
        for record in read_jsonl(path):
            key = (record["identity"], record["cell_key"])
            require(key in expected, "record outside frozen population")
            require(key not in by_key, "duplicate acquisition record")
            require("raw_completion" in record and isinstance(record.get("extraction"), dict),
                    "raw completion or blind extraction missing")
            require(isinstance(record["raw_completion"], str) or
                    (record["raw_completion"] is None and record["extraction"].get("extraction_status") == "engineering_failure"),
                    "invalid raw completion record")
            require(not {"target", "gold", "correct", "score"}.intersection(record), "gold/outcome in acquisition record")
            by_key[key] = record
    require(set(by_key) == expected, f"acquisition incomplete: {len(expected - set(by_key))} missing")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    seals = []
    for benchmark_name in BENCHMARKS:
        subset = [row for row in selected_inputs if row["benchmark"] == benchmark_name]
        current_benchmark = benchmark_name
        if not subset:
            continue
        destination = output / (current_benchmark + "_sealed.jsonl")
        with destination.open("x") as handle:
            for row in subset:
                for cell in CELLS:
                    record = by_key[(row["identity"], cell)]
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        seal = {"schema": "loopscope.phase12.benchmark_seal.v1", "benchmark": current_benchmark,
                "scope": "FORMAL_TEST" if formal else "SYNTHETIC", "cells": list(CELLS), "sample_n": len(subset), "record_n": len(subset) * len(CELLS),
                "identities": [row["identity"] for row in subset], "sealed_records": destination.name,
                "raw_and_blind_extraction_complete": True, "target_gold_loaded": False}
        write_json(output / (current_benchmark + "_seal.json"), seal)
        seals.append(seal)
    if benchmark is not None:
        require(len(seals) == 1, "benchmark input missing")
        return seals[0]
    require(not formal or [seal["benchmark"] for seal in seals] == list(BENCHMARKS), "phase benchmark membership differs")
    phase = {"schema": "loopscope.phase12.phase_seal.v1", "scope": "FORMAL_TEST" if formal else "SYNTHETIC",
             "cells": list(CELLS), "benchmarks": [seal["benchmark"] for seal in seals],
             "benchmark_seals": [seal["benchmark"] + "_seal.json" for seal in seals],
             "configuration_samples": len(expected), "raw_and_blind_extraction_complete": True,
             "all_benchmarks_sealed": [seal["benchmark"] for seal in seals] == list(BENCHMARKS),
             "target_gold_loaded": False, "scoring": "separate explicit scoring command after Gate D authorization"}
    write_json(output / "phase_seal.json", phase)
    return phase


def validate_phase_seal(path, *, allow_synthetic=False):
    """Read every sealed record so scoring cannot run on a partial acquisition."""
    path = Path(path)
    phase = json.loads(path.read_text())
    require(phase.get("schema") == "loopscope.phase12.phase_seal.v1" and
            phase.get("raw_and_blind_extraction_complete") is True and phase.get("target_gold_loaded") is False and
            phase.get("all_benchmarks_sealed") is True,
            "phase acquisition is not closed")
    require(phase.get("cells") == list(CELLS), "phase cells differ")
    formal = phase.get("scope") == "FORMAL_TEST"
    require(formal or (allow_synthetic and phase.get("scope") == "SYNTHETIC"), "synthetic seal requires explicit opt-in")
    require(not formal or phase.get("benchmarks") == list(BENCHMARKS), "formal benchmark seals incomplete")
    count = 0
    for benchmark, filename in zip(phase["benchmarks"], phase["benchmark_seals"]):
        seal_path = path.parent / filename
        seal = json.loads(seal_path.read_text())
        require(seal["benchmark"] == benchmark and seal["cells"] == list(CELLS), "benchmark seal binding differs")
        require(not formal or seal["sample_n"] == COUNTS[benchmark], "benchmark seal population differs")
        records = read_jsonl(seal_path.parent / seal["sealed_records"])
        pairs = [(record["identity"], record["cell_key"]) for record in records]
        expected = {(identity, cell) for identity in seal["identities"] for cell in CELLS}
        require(len(records) == seal["record_n"] == len(expected) and set(pairs) == expected,
                "sealed raw/extraction membership incomplete")
        require(all("raw_completion" in record and isinstance(record.get("extraction"), dict) for record in records),
                "sealed raw/extraction record missing")
        count += len(records)
    require(count == phase["configuration_samples"], "phase record count differs")
    return phase


def synthetic_inputs(*, long=False):
    """Nine artificial examples; long=True adds one controlled long context.

    Every prompt is written for engineering only and has no source-test text.
    The optional long case is a throughput/memory observation, not a claim of
    full 8192-output or upper-tail formal capacity coverage.
    """
    from .phase12_data import LOGIQA_INSTRUCTION, MATH_INSTRUCTION
    definitions = [
        ("logiqa2", "logiqa2", "choice", "A box contains two red balls and one blue ball. Which colour is more numerous?\n(A) red\n(B) blue\n(C) green\n(D) white", {}),
        ("math500", "math500", "boxed_math", "Compute one plus one.", {}),
        ("bbh", "synthetic_choice", "native_choice", "Which word names a colour?\n(A) red\n(B) table", {"options": [{"label": "A", "text": "red"}, {"label": "B", "text": "table"}]}),
        ("bbh", "boolean_expressions", "literal", "Evaluate True AND True.", {"values": ["False", "True"]}),
        ("bbh", "multistep_arithmetic_two", "signed_integer", "Compute 2 minus 5.", {}),
        ("bbh", "object_counting", "nonnegative_integer", "There are two apples and one pear. How many apples are there?", {}),
        ("bbh", "dyck_languages", "bracket_sequence", "Complete the bracket sequence: ( [", {"alphabet": ")]}>", "order_matters": True}),
        ("bbh", "word_sorting", "word_sequence", "Sort these words alphabetically: zebra apple.", {"order_matters": True}),
        ("bbh", "sports_understanding", "literal", "Can a football player kick a football? Answer yes or no in lowercase.", {"values": ["no", "yes"]}),
    ]
    if long:
        definitions.append(("math500", "synthetic_long_math", "boxed_math",
                            "This artificial ledger is irrelevant to the final sum.\n" +
                            "The ledger records a red item followed by a blue item.\n" * 650 +
                            "First enumerate the integers from 1 through 200 in order, with spaces between them. "
                            "After finishing the enumeration, compute one plus one and put only the sum in the final boxed answer.", {}))
    rows = []
    for index, (benchmark, task, kind, question, extra) in enumerate(definitions):
        if benchmark == "logiqa2":
            instruction = LOGIQA_INSTRUCTION
        elif benchmark == "math500":
            instruction = MATH_INSTRUCTION
        else:
            instruction = "Reason step by step and end with the explicit clause So the answer is followed by your answer."
        row = {"identity": f"phase12-synthetic/{index:02d}", "benchmark": benchmark, "task": task,
               "canonical_index": index, "source_index": index, "source_id": index,
               "engineering_synthetic": True, "question": question,
               "answer_spec": {"kind": kind, **extra},
               "user_message": "Engineering synthetic example; not a benchmark test item.\n" + instruction + "\n\n" + question}
        if benchmark == "logiqa2":
            row["answer_spec"]["labels"] = list("ABCD")
            row["options"] = ["red", "blue", "green", "white"]
        rows.append(row)
    rows.sort(key=lambda row: BENCHMARKS.index(row["benchmark"]))
    for index, row in enumerate(rows):
        row["canonical_index"] = index
    return rows


def close_phase(benchmark_seal_paths, output_path, *, formal=True):
    """Admit independent scoring only after all three benchmark seals exist."""
    paths = [Path(path).resolve() for path in benchmark_seal_paths]
    seals = [json.loads(path.read_text()) for path in paths]
    by_benchmark = {seal["benchmark"]: (seal, path) for seal, path in zip(seals, paths)}
    require(len(seals) == len(by_benchmark) == 3 and set(by_benchmark) == set(BENCHMARKS),
            "full phase requires exactly three benchmark seals")
    require(all(seal.get("scope") == ("FORMAL_TEST" if formal else "SYNTHETIC") for seal in seals),
            "benchmark scope differs")
    phase = {"schema": "loopscope.phase12.phase_seal.v1", "scope": "FORMAL_TEST" if formal else "SYNTHETIC",
             "cells": list(CELLS), "benchmarks": list(BENCHMARKS),
             "benchmark_seals": [str(by_benchmark[b][1]) for b in BENCHMARKS],
             "configuration_samples": sum(seal["record_n"] for seal in seals),
             "raw_and_blind_extraction_complete": True, "all_benchmarks_sealed": True,
             "target_gold_loaded": False,
             "scoring": "separate explicit scoring command after Gate D authorization"}
    # Verify before committing the final closure file; use no gold and no digest.
    for benchmark in BENCHMARKS:
        seal, seal_path = by_benchmark[benchmark]
        require(seal["cells"] == list(CELLS) and seal["raw_and_blind_extraction_complete"] is True,
                "benchmark acquisition is incomplete")
        require(not formal or seal["sample_n"] == COUNTS[benchmark], "formal benchmark count differs")
        records = read_jsonl(seal_path.parent / seal["sealed_records"])
        expected = {(identity, cell) for identity in seal["identities"] for cell in CELLS}
        actual = [(record["identity"], record["cell_key"]) for record in records]
        require(len(actual) == len(expected) == seal["record_n"] and set(actual) == expected,
                "benchmark raw/extraction population differs")
        require(all("raw_completion" in record and isinstance(record.get("extraction"), dict) for record in records),
                "benchmark raw/extraction missing")
    write_json(output_path, phase)
    return phase


def missing_work(inputs, record_paths):
    """Preserve successful pairs; schedule only absent or engineering-failed work."""
    expected = {(row["identity"], cell): (index, cell)
                for index, row in enumerate(inputs) for cell in CELLS}
    successful = set()
    for path in record_paths:
        for record in read_jsonl(path):
            pair = (record["identity"], record["cell_key"])
            require(pair in expected, "resume record outside frozen population")
            if record.get("status") == "OK":
                require(isinstance(record.get("raw_completion"), str) and
                        isinstance(record.get("extraction"), dict), "successful record lacks raw/extraction")
                require(pair not in successful, "duplicate successful resume record")
                successful.add(pair)
    return [{"canonical_index": index, "cell_key": cell}
            for pair, (index, cell) in expected.items() if pair not in successful]
