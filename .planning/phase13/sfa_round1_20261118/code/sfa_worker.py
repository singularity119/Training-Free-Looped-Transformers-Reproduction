"""Phase 13 SFA acquisition on the historical Qwen generation path."""
import argparse
import json
import os
from pathlib import Path
import time

from phase12_worker import LayerCalls, interrupt_on_termination
from phase13_gpqa_retest_worker import load_runtime
from tflt.loopscope.phase11_accuracy import termination
from tflt.loopscope.phase11_adapter import generation_forward_context
from tflt.loopscope.phase11_runtime import validate_calls
from tflt.loopscope.phase13_gpqa_retest import (
    EOS_IDS, LEGACY_MODEL_DIR, MAX_LENGTH, generation_config, loop_config, require, write_json,
)
from sfa_runtime import make_runtime


FILES = {"GPQA": "gpqa_main", "MMLU-Pro": "mmlupro", "LogiQA": "logiqa2", "BBH": "bbh"}
COUNTS = {"GPQA": 448, "MMLU-Pro": 1203, "LogiQA": 256, "BBH": 256}
MODEL_SEED = 20261104


def cells():
    return [dict(group_id=f"sfa_{policy}_m{m}_l{strength:.1f}", policy=policy, k=2,
                 m=m, strength=strength, direction_estimator="sfa_power")
            for policy in ("fixed_t0", "current_t") for m in (1, 2)
            for strength in (.1, .5, .9, 1.)]


def assignments(root, mode):
    config = json.loads((root / "config.json").read_text())
    groups = cells()
    require(config["cells"] == groups and mode in ("smoke", "formal"), "invalid SFA manifest")
    result = []
    for bench, filename in FILES.items():
        with (root / "inputs" / (filename + ".jsonl")).open() as stream:
            rows = [json.loads(line) for line in stream]
        require(len(rows) == len({r["identity"] for r in rows}) == COUNTS[bench], "invalid input count")
        for i, row in enumerate(rows):
            require(row["bench"] == bench and row["bench_index"] == i, "panel order mismatch")
            require(not {"gold", "answer", "target", "answer_index"}.intersection(row), "label in input")
        selected = groups
        if mode == "smoke":
            rows = [max(rows, key=lambda r: len(r["input_ids"]))]
            selected = [groups[0], groups[-1]]
        result.extend((row, group) for row in rows for group in selected)
    work = list(enumerate(result))
    if config.get("missing_only"):
        requested = list(map(tuple, json.loads((root / "missing_keys.json").read_text())))
        keys = set(requested)
        work = [(i,(r,g)) for i,(r,g) in work if (r["bench"],r["identity"],g["group_id"]) in keys]
        require(len(work) == len(keys) == len(requested), "invalid missing-key list")
    return work


def acquire(torch, model, tokenizer, row, cell, limit):
    from tflt.wrapper import looped_model
    ids = row["input_ids"]
    require(tokenizer.encode(row["prompt"], add_special_tokens=False) == ids, "prompt token mismatch")
    require(len(ids) + 8192 <= MAX_LENGTH, "context overflow")
    runtime = make_runtime(cell, row["bench"])
    config = generation_config(model, limit)
    inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
    calls = LayerCalls(model)
    try:
        torch.cuda.synchronize()
        start = time.monotonic()
        with looped_model(model, loop_config(cell, runtime)), generation_forward_context(
                model, runtime, row["identity"], ids, attention_mask=[1]*len(ids),
                special_ids=tokenizer.all_special_ids, pad_token_id=tokenizer.pad_token_id) as lifecycle:
            generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       generation_config=config)[0].tolist()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        require(generated[:len(ids)] == ids, "generated prefix differs")
        output = generated[len(ids):]
        proof = calls.validate({"arm":"Online", "k":2}, lifecycle)
        proof.update(prefill_count=lifecycle["prefill_count"], decode_count=lifecycle["decode_count"],
                     last_cache_length=lifecycle["forwards"][-1]["cache_length_after"],
                     cache_growth_closed=True, cache_strategy="first", decode_mode="full")
        validate_calls(runtime)
        diag = runtime.compact_summary()
        require(diag["bank_released"] and diag["decode_refits"] == 0 and diag["fit_error_count"] == 0
                and diag["fit_count"] == (1 if cell["policy"] == "fixed_t0" else 2),
                "direction bank lifecycle differs")
        return dict(raw_completion=tokenizer.decode(output, skip_special_tokens=True),
                    generated_text_with_special_tokens=tokenizer.decode(output, skip_special_tokens=False),
                    generated_token_ids=output, runtime_evidence=proof, diagnostics=diag,
                    effective_generation_config=config.to_dict(), elapsed_seconds=elapsed,
                    elapsed_scope="synchronized per-question loop/generate through native output and teardown",
                    **termination(output, EOS_IDS, limit))
    finally:
        calls.close()


def main(root, rank, world):
    config = json.loads((root / "config.json").read_text())
    mode = config["mode"]
    require(0 <= rank < world == config["cards"] * config["packing"], "rank topology mismatch")
    limit = 4 if mode == "smoke" else 8192
    work = assignments(root, mode)[rank::world]
    directory = root / "output" / f"worker-{rank}"
    directory.mkdir(exist_ok=False)
    completed = 0
    active = {}
    with interrupt_on_termination():
        try:
            if work:
                torch, model, tokenizer, env = load_runtime(Path(LEGACY_MODEL_DIR), "cu121", "existing_phase13_oss")
                write_json(directory / "environment.json", dict(env, rank=rank, world=world,
                           visible_device=os.environ["CUDA_VISIBLE_DEVICES"]))
            for i, (row, cell) in work:
                active = dict(work_index=i, bench=row["bench"], identity=row["identity"], group_id=cell["group_id"])
                torch.manual_seed(MODEL_SEED)
                torch.cuda.manual_seed_all(MODEL_SEED)
                torch.cuda.reset_peak_memory_stats()
                result = acquire(torch, model, tokenizer, row, cell, limit)
                meta = dict(row)
                meta["input_token_ids"] = meta.pop("input_ids")
                record = dict(meta, **result, config=cell, mode=mode, status="OK",
                              schema="loopscope.phase13.sfa.v1", work_index=i, group_id=cell["group_id"],
                              model_seed=MODEL_SEED, target_gold_loaded=False, rank=rank,
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
                write_json(directory / "records" / f"{i:06d}.json", record)
                completed += 1
            write_json(directory / "complete.json", dict(completed=completed, assigned=len(work)))
        except BaseException as exc:
            write_json(directory / "failure.json", dict(active, completed=completed,
                       exception=type(exc).__name__, reason=str(exc)))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--world", required=True, type=int)
    args = parser.parse_args()
    main(args.root, args.rank, args.world)
