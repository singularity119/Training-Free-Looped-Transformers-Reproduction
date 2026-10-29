"""Frozen five-benchmark acquisition contract, without model imports or gold reads.

The original three-benchmark pipeline remains an immutable historical contract.
This module only loads inference views and plans raw, independent responses.
"""
from __future__ import annotations

from collections import Counter
import copy
from functools import lru_cache
import json
from pathlib import Path

from .phase12_pipeline import selected_cells as original_cells

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "UNVERIFIED_OSS_COPY"
RAW_SCHEMA = "loopscope.phase12.followup.raw.v1"
BENCHMARKS = ("autologi", "aime2025", "zebralogic", "livecodebench", "supergpqa")
COUNTS = dict(zip(BENCHMARKS, (2458, 30, 1000, 167, 26529)))
CELLS = ("native", "loop_k2", "current_t_k2_l05", "loop_k3", "fixed_t0_k3_l09")
SEED = 20261026
MAX_LENGTH = 262144
EOS_IDS = [151645, 151643]
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8,
            "top_k": 20, "presence_penalty": 1.5, "num_beams": 1,
            "repetition_penalty": 1.0, "use_cache": True,
            "presence_penalty_scope": "generated_only_unique_additive_before_warpers"}
FORBIDDEN = {"gold", "target", "answer", "answer_letter", "canonical_answer", "solution",
             "correct", "score", "verifier", "constraint_list", "private_test_cases",
             "public_test_cases", "extraction"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def benchmark_name(row):
    name = row["benchmark"] if isinstance(row, dict) else row
    return "livecodebench" if name == "livecodebench_v5" else name


def max_new_tokens(benchmark):
    require(benchmark_name(benchmark) in BENCHMARKS, "unknown acquisition benchmark")
    return 38912 if benchmark_name(benchmark) == "aime2025" else 32768


generation_budget = max_new_tokens


def load_inputs(inference_dir, *, formal=True):
    """Read five explicitly staged inference files, never recurse a package root."""
    root = Path(inference_dir)
    rows = []
    for benchmark in BENCHMARKS:
        with (root / (benchmark + ".jsonl")).open(encoding="utf-8") as stream:
            subset = [json.loads(line) for line in stream if line.strip()]
        require(all(benchmark_name(row) == benchmark for row in subset),
                "staged inference file contains a different benchmark")
        rows.extend(subset)
    validate_inputs(rows, formal=formal)
    return [dict(row, canonical_index=index) for index, row in enumerate(rows)]


def validate_inputs(rows, *, formal=True):
    require(bool(rows), "empty acquisition inputs")
    identities = [row["identity"] for row in rows]
    require(all(isinstance(identity, str) and identity for identity in identities)
            and len(identities) == len(set(identities)), "input identity collision or invalid identity")
    for index, row in enumerate(rows):
        require(not FORBIDDEN.intersection(row), "gold/scoring fields in inference input")
        require(benchmark_name(row) in BENCHMARKS and isinstance(row.get("user_message"), str)
                and row["user_message"], "invalid inference prompt")
        require(row.get("canonical_index", index) == index, "canonical input order differs")
        require(isinstance(row.get("task"), str) and row["task"], "input task missing")
        if formal and benchmark_name(row) == "supergpqa":
            alignment = row.get("qwen_alignment", {})
            require(alignment.get("prepared_shots") == 5 and alignment.get("prepared_cot") is True,
                    "SuperGPQA must use the accepted five-shot CoT overlay")
        if benchmark_name(row) == "livecodebench":
            require(isinstance(row.get("system_message"), str) and row["system_message"],
                    "LiveCodeBench author system message missing")
    if formal:
        require(dict(Counter(benchmark_name(row) for row in rows)) == COUNTS,
                "formal five-benchmark population differs")
        require([benchmark_name(row) for row in rows] ==
                [benchmark for benchmark in BENCHMARKS for _ in range(COUNTS[benchmark])],
                "canonical benchmark order differs")
    return rows


def selected_cells(benchmark=None):
    """Retain the original five numerical recipes; replace only the new contract."""
    result = copy.deepcopy(original_cells())
    budget = max_new_tokens(benchmark or "autologi")
    for key, cell in result.items():
        cell.update(cell_id="phase12-five-bench-" + key, max_new_tokens=budget,
                    sampling=copy.deepcopy(SAMPLING),
                    acquisition_contract="phase12-five-bench-20261028")
    return result


def prepare_row(row, tokenizer, max_new_tokens=None):
    """Render accepted packed user text once; preserve LCB's separate system turn."""
    budget = generation_budget(row["benchmark"]) if max_new_tokens is None else max_new_tokens
    require(type(budget) is int and 0 < budget <= 38912, "invalid generation budget")
    messages = []
    if benchmark_name(row) == "livecodebench":
        require(isinstance(row.get("system_message"), str) and row["system_message"],
                "LiveCodeBench system message missing")
        messages.append({"role": "system", "content": row["system_message"]})
    messages.append({"role": "user", "content": row["user_message"]})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    require(tokenizer.encode(prompt, add_special_tokens=False) == ids,
            "native chat text and token projections differ")
    require(len(ids) + budget <= MAX_LENGTH, "untruncated input plus budget exceeds native context")
    return dict(row, prompt=prompt, input_ids=ids, prompt_token_length=len(ids))


def key(record):
    names = ("identity", "cell_id", "rollout_id")
    require(all(isinstance(record.get(name), str) and record[name] for name in names),
            "response identity/cell_id/rollout_id missing")
    return tuple(record[name] for name in names)


def schedule(rows, *, formal=True):
    validate_inputs(rows, formal=formal)
    cells = selected_cells()
    planned = []
    for index, row in enumerate(rows):
        benchmark = benchmark_name(row)
        for cell_key in CELLS:
            for rollout_index in range(64 if benchmark == "aime2025" else 1):
                planned.append({"identity": row["identity"], "canonical_index": index,
                    "benchmark": benchmark, "task": row["task"], "cell_key": cell_key,
                    "cell_id": cells[cell_key]["cell_id"], "rollout_index": rollout_index,
                    "rollout_id": row["identity"] + f"/rollout-{rollout_index:03d}",
                    "seed": SEED + 64 * index + rollout_index,
                    "max_new_tokens": max_new_tokens(benchmark)})
    require(len({key(item) for item in planned}) == len(planned), "planned response identity collision")
    require(not formal or len(planned) == 160370, "formal response matrix differs")
    return planned


def assigned_work(planned, world_size, rank, packing=1, slot=0, selection=None):
    """Stable global response index sharding; packing only partitions each rank."""
    require(type(world_size) is int and world_size in (1, 6, 8, 16)
            and type(rank) is int and 0 <= rank < world_size, "invalid physical rank/world size")
    require(type(packing) is int and packing in (1, 2, 3) and (packing != 3 or world_size in (6, 16))
            and type(slot) is int and 0 <= slot < packing, "invalid independent worker packing")
    wanted = None
    if selection is not None:
        wanted = {key(item) for item in selection}
        require(len(wanted) == len(selection), "duplicate missing-only selection")
        require(wanted <= {key(item) for item in planned}, "selection outside planned population")
    rank_work = [item for index, item in enumerate(planned) if index % world_size == rank]
    # Filter after stable partition: removing completed work does not remap slots.
    return [item for item in rank_work[slot::packing] if wanted is None or key(item) in wanted]


class GeneratedOnlyPresencePenalty:
    """HF-compatible callable, applied before temperature/top-k/top-p warpers.

    No prompt-only token is penalized. A generated token is penalized once even
    when repeated. Tensor operations remain on the model device; no CPU copies.
    """
    def __init__(self, prompt_length, penalty=1.5):
        require(type(prompt_length) is int and prompt_length >= 0, "invalid prompt boundary")
        require(penalty == 1.5, "frozen generated-only presence penalty must be 1.5")
        self.prompt_length = prompt_length
        self.penalty = float(penalty)

    def __call__(self, input_ids, scores):
        require(input_ids.shape[1] >= self.prompt_length, "generation prefix shorter than prompt")
        for batch_index in range(input_ids.shape[0]):
            generated = input_ids[batch_index, self.prompt_length:].unique()
            scores[batch_index, generated] -= self.penalty
        return scores


@lru_cache(maxsize=10)
def _validation_cell(benchmark, cell_key):
    # The final verifier can inspect160370 records without cloning five recipes
    # for every record. Cached values remain private and are never mutated.
    return selected_cells(benchmark)[cell_key]


def validate_raw(record, planned, row=None):
    """Validate reusable successful raw, without parsing a predicted answer."""
    require(record.get("schema") == RAW_SCHEMA and record.get("status") == "OK",
            "raw is not a successful followup acquisition")
    require(not FORBIDDEN.intersection(record), "raw contains scoring decisions or gold")
    require(record.get("target_gold_loaded") is False, "raw outcome barrier differs")
    require(key(record) == key(planned), "raw response identity differs")
    for name in ("canonical_index", "cell_key", "rollout_index", "seed", "max_new_tokens"):
        require(record.get(name) == planned[name], "raw " + name + " differs from plan")
    require(benchmark_name(record) == benchmark_name(planned), "raw benchmark differs")
    require(record.get("task") == planned["task"], "raw task differs")
    cell = _validation_cell(planned["benchmark"], planned["cell_key"])
    require(record.get("cell") == cell, "raw numerical or generation recipe differs")
    require(isinstance(record.get("raw_completion"), str)
            and isinstance(record.get("generated_text_with_special_tokens"), str),
            "complete raw text missing")
    ids = record.get("generated_token_ids")
    require(isinstance(ids, list) and ids and all(type(token) is int and token >= 0 for token in ids)
            and len(ids) <= planned["max_new_tokens"]
            and record.get("generated_token_count") == len(ids), "generated token array incomplete")
    input_ids = record.get("input_token_ids")
    require(isinstance(input_ids, list) and input_ids
            and all(type(token) is int and token >= 0 for token in input_ids)
            and record.get("prompt_token_length") == len(input_ids), "input token array incomplete")
    require(len(input_ids) + planned["max_new_tokens"] <= MAX_LENGTH, "raw context exceeds native bound")
    require(not any(token in EOS_IDS for token in ids[:-1]), "tokens follow native EOS")
    ended = ids[-1] in EOS_IDS
    require(ended or len(ids) == planned["max_new_tokens"], "raw stopped before EOS or budget")
    require(record.get("eos_reached") is ended, "raw EOS status differs")
    if row is not None:
        require(row["identity"] == record["identity"], "raw input identity differs")
        if "input_ids" in row:
            require(input_ids == row["input_ids"], "raw prompt token IDs differ")
    return key(record)


def recover_successful(records, expected):
    """Retain all valid complete raws, including eventual parser failures."""
    lookup = {key(item): item for item in expected}
    require(len(lookup) == len(expected), "duplicate expected response")
    successful = {}
    for record in records:
        identity = key(record)
        require(identity in lookup, "prior attempt record outside planned population")
        if record.get("status") != "OK":
            continue  # Failed attempt evidence stays at its original path.
        validate_raw(record, lookup[identity])
        require(identity not in successful, "duplicate prior successful response")
        successful[identity] = record
    return successful, [item for item in expected if key(item) not in successful]
