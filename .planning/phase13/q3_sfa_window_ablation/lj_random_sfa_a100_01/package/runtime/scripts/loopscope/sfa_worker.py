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
    EOS_IDS, LEGACY_MODEL_DIR, MAX_LENGTH, generation_config, loop_config, require,
)
from resume_io import finish_shard, put
from resume_io import put as write_json
from sfa_runtime import make_runtime


FILES = {"GPQA": "gpqa_main", "MMLU-Pro": "mmlupro", "LogiQA": "logiqa2", "BBH": "bbh"}
COUNTS = {"GPQA": 448, "MMLU-Pro": 1203, "LogiQA": 256, "BBH": 256}
MODEL_SEED = 20261104


def panel(root):
    result = []
    for bench, filename in FILES.items():
        with (root / "inputs" / (filename + ".jsonl")).open() as stream:
            rows = [json.loads(line) for line in stream]
        require(len(rows) == len({r["identity"] for r in rows}) == COUNTS[bench], "panel count")
        require(all(r["bench"] == bench and r["bench_index"] == i for i,r in enumerate(rows)), "panel order")
        result.extend(rows)
    return result


def acquire(torch, model, tokenizer, row, cell, limit, window):
    from tflt.wrapper import looped_model
    ids = row["input_ids"]
    require(tokenizer.encode(row["prompt"], add_special_tokens=False) == ids, "prompt token mismatch")
    require(len(ids) + 8192 <= MAX_LENGTH, "context overflow")
    runtime = make_runtime(cell, row["bench"])
    config = generation_config(model, limit)
    inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
    calls = LayerCalls(model, window)
    try:
        torch.cuda.synchronize()
        start = time.monotonic()
        with looped_model(model, loop_config(cell, runtime, window)), generation_forward_context(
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
                and diag["fit_count"] == (1 if cell["policy"] in ("fixed_t0","fixed_t0_all") else 2),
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
    rows = panel(root)
    manifest = json.loads((root / "missing_manifest.json").read_bytes())
    require([row["identity"] for row in rows] == manifest["panel_identities"], "panel identity drift")
    directory = Path(os.environ["Q39_DIAGNOSTICS"]) / f"worker-{rank}"
    directory.mkdir(exist_ok=False)
    active = {}
    with interrupt_on_termination():
        try:
            from tflt.loopscope.phase13_gpqa_retest import acquire as historical_svd
            torch,model,tokenizer,environment = load_runtime(Path(LEGACY_MODEL_DIR),"cu121","existing_phase13_oss")
            write_json(directory/"environment.json",environment)
            device = torch.cuda.get_device_name(0)
            require("A100" in device, "expected A100 allocation")
            for spec in config["groups"]:
                ci = spec["original_group_index"]
                missing = set(manifest["missing_indices"][str(ci)])
                window, cell = spec["window"], spec["config"]
                group = root/"output"/f"w{window[0]}_{window[1]}"/cell["group_id"]
                group.mkdir(parents=True,exist_ok=True)
                ready = group/"_SUCCESS.json"
                if ready.exists():
                    completed = json.loads(ready.read_text())
                    require(completed["config"] == cell and completed["rows"] == len(rows)
                            and completed["window"] == window and len(completed["shards"]) == world,
                            "invalid group completion marker")
                    continue
                def generate(i):
                    nonlocal active
                    row = rows[i]
                    active = dict(group_id=cell["group_id"],bench=row["bench"],identity=row["identity"])
                    previous_rank = i % 80
                    source = Path(config["prior_root"]) / group.relative_to(root) / "records" / f"{previous_rank:03d}" / f"{i:05d}.json"
                    if i not in missing:
                        from resume_io import validate
                        prior = validate(json.loads(source.read_bytes()), row, cell, ci*len(rows)+i, previous_rank, window)
                        return dict(prior, rank=rank, reused_from=str(source), source_rank=previous_rank,
                                    source_device="L20Z",source_run=Path(config["prior_root"]).name)
                    torch.manual_seed(MODEL_SEED)
                    torch.cuda.manual_seed_all(MODEL_SEED)
                    if cell.get("direction_estimator") == "sfa_power":
                        result = acquire(torch,model,tokenizer,row,cell,limit,window)
                    else:
                        require(tokenizer.encode(row["prompt"],add_special_tokens=False)==row["input_ids"],"token drift")
                        require(window == [18,22] and cell["policy"] == "loop", "unexpected ordinary Loop window or policy")
                        result = historical_svd(torch,model,tokenizer,row,cell,LayerCalls,limit)
                    meta = dict(row)
                    meta["input_token_ids"] = meta.pop("input_ids")
                    record = dict(meta, **result,config=cell,group_id=cell["group_id"],window=window,
                                  work_index=ci*len(rows)+i,rank=rank,model_seed=MODEL_SEED,target_gold_loaded=False)
                    record.update(source_device=device, source_run=root.name, source_rank=rank)
                    return record
                finish_shard(group,root,rows,cell,ci,rank,world,generate,window)
                ready = group/"_SUCCESS.json"
                if rank == 0:
                    files = [group/f"done-{k:03d}.json" for k in range(world)]
                    while True:
                        try:
                            receipts = [json.loads(path.read_text()) for path in files]
                            break
                        except (FileNotFoundError,json.JSONDecodeError):
                            time.sleep(3)
                    require(all(v["rows"]==len(range(k,len(rows),world)) for k,v in enumerate(receipts)), "shard coverage")
                    put(ready,dict(group_id=cell["group_id"],config=cell,window=window,rows=len(rows),
                                          benchmark_counts=COUNTS,shards=receipts))
                else:
                    while not ready.exists():
                        time.sleep(2)
            write_json(directory/"complete.json",dict(groups=len(config["groups"])))
        except BaseException as exc:
            write_json(directory / "failure.json", dict(active,
                       exception=type(exc).__name__, reason=str(exc)))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--world", required=True, type=int)
    args = parser.parse_args()
    main(args.root, args.rank, args.world)
