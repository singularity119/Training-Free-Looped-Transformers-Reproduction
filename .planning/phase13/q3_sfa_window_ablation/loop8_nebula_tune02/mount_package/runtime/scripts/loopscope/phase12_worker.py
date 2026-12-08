#!/usr/bin/env python3
"""Five frozen Phase12 arms, gold-free generation and blind extraction only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

from tflt.loopscope.phase12_data import require

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EOS_IDS = [151645, 151643]
MAX_NEW_TOKENS = 8192
MAX_LENGTH = 262144
SEED = 20261026


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def persist_record(root, sequence, record, progress):
    """Close one original raw record and its small immutable progress snapshot."""
    require(type(sequence) is int and sequence > 0, "record sequence must be positive")
    # Serialize before opening so a serialization error cannot leave a partial file.
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    root = Path(root)
    record_dir, progress_dir = root / "records", root / "progress"
    record_dir.mkdir(exist_ok=True)
    progress_dir.mkdir(exist_ok=True)
    with (record_dir / ("record-%06d.jsonl" % sequence)).open("x", encoding="utf-8") as stream:
        stream.write(payload)
    write_json(progress_dir / ("progress-%06d.json" % sequence), progress)


def handle_termination(signum, frame):
    """Unwind the ordinary failure/close path when the platform stops a worker."""
    raise KeyboardInterrupt("Phase12 worker received " + signal.Signals(signum).name)


@contextmanager
def interrupt_on_termination():
    previous = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        for signum in previous:
            signal.signal(signum, handle_termination)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def generation_options(synthetic=False, short_limit=64, minimum=0):
    require(synthetic or (short_limit == 64 and minimum == 0),
            "generation controls are restricted to synthetic inputs")
    limit = short_limit if synthetic else MAX_NEW_TOKENS
    require(type(limit) is int and 0 < limit <= MAX_NEW_TOKENS and 0 <= minimum <= limit,
            "invalid synthetic generation bound")
    options = dict(do_sample=False, num_beams=1, repetition_penalty=1.0,
                   use_cache=True, max_new_tokens=limit, eos_token_id=list(EOS_IDS))
    if minimum:
        options["min_new_tokens"] = minimum
    return options


def select_work(rows, world_size, rank, cells, selection=None):
    """Select declared scheduling pairs while retaining the complete matrix/order."""
    from tflt.loopscope.phase12_pipeline import CELLS, assignments
    selected_pairs = None
    if selection is not None:
        require(isinstance(selection, list), "selection must be a list of canonical-index/cell pairs")
        selected_pairs = set()
        for item in selection:
            require(isinstance(item, dict) and set(item) == {"canonical_index", "cell_key"},
                    "selection requires exact canonical_index and cell_key fields")
            index, cell = item["canonical_index"], item["cell_key"]
            require(type(index) is int and 0 <= index < len(rows) and cell in CELLS,
                    "selection pair is outside the frozen population")
            pair = (index, cell)
            require(pair not in selected_pairs, "duplicate selection pair")
            selected_pairs.add(pair)
    return [item for item in assignments(rows, world_size)
            if item["rank"] == rank and item["cell_key"] in cells and
            (selected_pairs is None or (item["canonical_index"], item["cell_key"]) in selected_pairs)]


def load_runtime(model_dir, gpu_family="H20"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Phase12 requires exactly one CUDA device per worker")
    require(gpu_family in ("A100", "H20") and gpu_family in torch.cuda.get_device_name(0).upper(),
            "Phase12 worker GPU differs from explicitly authorized family")
    require(importlib.metadata.version("transformers") == "4.51.3", "transformers must be 4.51.3")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
        trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    require(model.dtype == torch.bfloat16 and model.config.model_type == "qwen3" and
            model.config.num_hidden_layers == 36 and model.config.hidden_size == 2560 and
            model.config.max_position_embeddings == MAX_LENGTH and model.config.rope_scaling is None,
            "frozen BF16 model architecture/context differs")
    eos = model.generation_config.eos_token_id
    require(([eos] if isinstance(eos, int) else list(eos)) == EOS_IDS, "native model EOS differs")
    require(tokenizer.pad_token_id == 151643, "native padding token differs")
    torch.set_grad_enabled(False)
    env = {"model": MODEL, "model_dir": str(model_dir), "model_revision": "UNVERIFIED_OSS_COPY",
        "tokenizer_revision": "UNVERIFIED_OSS_COPY", "dtype": str(model.dtype), "python": sys.version,
        "platform": platform.platform(), "gpu": torch.cuda.get_device_name(0),
        "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "cuda": torch.version.cuda, "versions": {name: importlib.metadata.version(name)
        for name in ("torch", "transformers")}, "native_eos_ids": EOS_IDS,
        "batch_size": 1, "packing": 1, "target_gold_loaded": False}
    return torch, model, tokenizer, env


class LayerCalls:
    """Count actual original layer calls without fitting directions or changing tensors."""
    def __init__(self, model, window=(18,22)):
        self.window = tuple(window)
        self.counts = {str(i): {"prefill": 0, "decode": 0} for i in range(*self.window)}
        self.handles = []
        for i in range(*self.window):
            def hook(module, args, kwargs, index=i):
                hidden = args[0] if args else kwargs["hidden_states"]
                stage = "decode" if hidden.shape[1] == 1 else "prefill"
                self.counts[str(index)][stage] += 1
            self.handles.append(model.model.layers[i].register_forward_pre_hook(hook, with_kwargs=True))

    def close(self):
        for handle in self.handles:
            handle.remove()

    def validate(self, cell, lifecycle):
        multiplier = 1 if cell["arm"] == "Native" else cell["k"] + 1
        for counts in self.counts.values():
            require(counts == {"prefill": lifecycle["prefill_count"] * multiplier,
                               "decode": lifecycle["decode_count"] * multiplier},
                    "actual layer calls differ from Native or K-loop plus cache-first stash")
        return {"original_layer_calls": self.counts, "calls_per_forward_per_layer": multiplier,
                "window_zero_based_inclusive": [self.window[0], self.window[1]-1], "boundaries": list(self.window),
                "spectral_runtime_created": cell["arm"] == "Online",
                "direction_fitting_enabled": cell["arm"] == "Online"}


def acquire(torch, model, tokenizer, row, cell, options):
    from tflt.wrapper import looped_model
    from tflt.loopscope.phase11_adapter import generation_forward_context
    from tflt.loopscope.phase11_runtime import make_runtime
    from run_phase11_accuracy import make_loop_config, runtime_telemetry
    from tflt.loopscope.phase11_accuracy import termination
    from tflt.loopscope.phase12_scoring import extract

    tokens = row["input_ids"]
    require(tokenizer.encode(row["prompt"], add_special_tokens=False) == tokens,
            "tokenizer and complete chat projection differ")
    require(len(tokens) + MAX_NEW_TOKENS <= MAX_LENGTH, "untruncated input plus8192 exceeds context")
    runtime = make_runtime(cell)  # Native/Loop return None, without spectral work.
    require((runtime is None) == (cell["arm"] != "Online"), "ordinary Loop acquired a spectral runtime")
    manager = nullcontext() if cell["arm"] == "Native" else looped_model(model, make_loop_config(cell, runtime))
    inputs = torch.tensor([tokens], dtype=torch.long, device=model.device)
    attention = torch.ones_like(inputs)
    calls = LayerCalls(model)
    try:
        with manager, generation_forward_context(model, runtime, row["identity"], tokens,
                attention_mask=[1] * len(tokens), special_ids=tokenizer.all_special_ids,
                pad_token_id=tokenizer.pad_token_id) as lifecycle:
            generated = model.generate(input_ids=inputs, attention_mask=attention,
                                       pad_token_id=tokenizer.pad_token_id, **options)[0].tolist()
        require(generated[:len(tokens)] == tokens, "generated sequence does not preserve full prompt")
        ids = generated[len(tokens):]
        completion = tokenizer.decode(ids, skip_special_tokens=True)
        proof = calls.validate(cell, lifecycle)
        if runtime is not None:
            proof["online"] = runtime_telemetry(runtime)
        proof.update(prefill_count=lifecycle["prefill_count"], decode_count=lifecycle["decode_count"],
            prefill_input_tokens=len(tokens), cache_growth_closed=True,
            last_cache_length=lifecycle["forwards"][-1]["cache_length_after"])
        return {"raw_completion": completion, "generated_text_with_special_tokens":
            tokenizer.decode(ids, skip_special_tokens=False), "generated_token_ids": ids,
            **termination(ids, EOS_IDS, options["max_new_tokens"]),
            "extraction": extract(row, completion), "runtime_evidence": proof}
    finally:
        calls.close()


def run(args):
    from tflt.loopscope.phase12_pipeline import load_inputs, selected_cells, prepare_row
    from run_phase11_accuracy import ForwardTiming
    rows = load_inputs(args.inference_dir, formal=not args.synthetic)
    require(0 <= args.rank < args.world_size and args.world_size in (1, 16), "invalid worker rank/world size")
    require(bool(rows) and all(bool(r.get("engineering_synthetic", False)) == args.synthetic for r in rows),
            "synthetic flag and input scope differ")
    cells = selected_cells()
    selected = args.cells.split(",") if args.cells else list(cells)
    require(len(set(selected)) == len(selected) and all(k in cells for k in selected), "unknown/repeated cell")
    require(args.synthetic or selected == list(cells), "formal acquisition always schedules all five arms")
    options = generation_options(args.synthetic, args.synthetic_max_new_tokens, args.synthetic_min_new_tokens)
    selection = json.loads(args.selection_file.read_text()) if args.selection_file is not None else None
    work = select_work(rows, args.world_size, args.rank, selected, selection)
    packing, slot = getattr(args, "packing", 1), getattr(args, "slot", 0)
    require(type(packing) is int and 1 <= packing <= 4 and type(slot) is int and 0 <= slot < packing,
            "invalid independent worker packing/slot")
    allocation = {"packing": packing, "slot": slot,
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    source_info = Path(__file__).resolve().parents[2] / "bundle-info.json"
    source = json.loads(source_info.read_text()) if source_info.exists() else {"source_commit": args.source_commit}
    started = time.monotonic()
    write_json(root / "command_args.json", {"argv": sys.argv, "rank": args.rank, "world_size": args.world_size,
        "inference_dir": str(args.inference_dir), "engineering_synthetic": args.synthetic,
        "effective_generation": options, "formal_max_new_tokens": MAX_NEW_TOKENS,
        "model_revision": "UNVERIFIED_OSS_COPY", "source": source, "assigned_count": len(work),
        "cells": selected, "scheduling_selection": selection, **allocation, "target_gold_loaded": False})
    completed, total_tokens, timing, torch = 0, 0, None, None
    stage, item = "runtime_load", None
    with interrupt_on_termination(), (root / "records.jsonl").open("x", encoding="utf-8") as records:
        try:
            torch, model, tokenizer, env = load_runtime(args.model_dir, args.gpu_family)
            env.update(allocation)
            write_json(root / "env.json", env)
            timing = ForwardTiming(torch, model, "phase12")
            prepared = {}
            for item in work:
                index = item["canonical_index"]
                stage = "tokenization"
                if index not in prepared:
                    prepared[index] = prepare_row(rows[index], tokenizer)
                row = prepared[index]
                stage = "generation"
                seed = SEED + index
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                began = time.monotonic()
                result = acquire(torch, model, tokenizer, row, cells[item["cell_key"]], options)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - began
                record = {"schema": "loopscope.phase12.raw.v1", "identity": row["identity"],
                    "canonical_index": index, "benchmark": row["benchmark"], "task": row["task"],
                    "cell_key": item["cell_key"], "cell": cells[item["cell_key"]], "status": "OK",
                    "seed": seed, "rank": args.rank, "world_size": args.world_size,
                    "engineering_synthetic": args.synthetic, "prompt_token_length": len(row["input_ids"]),
                    "input_token_ids": row["input_ids"], "elapsed_seconds": elapsed,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                    "gpu_hours": elapsed / 3600, "target_gold_loaded": False,
                    **result, **timing.summary()}
                stage = "raw_write"
                persist_record(root, completed + 1, record, {
                    "status": "RECORD_COMMITTED", "completed": completed + 1,
                    "assigned_count": len(work), "elapsed_seconds": time.monotonic() - started,
                    "generated_tokens": total_tokens + result["generated_token_count"],
                    "latest_generated_tokens": result["generated_token_count"],
                    "identity": row["identity"], "cell_key": item["cell_key"],
                    "canonical_index": index, "rank": args.rank, "world_size": args.world_size,
                    "peak_allocated_bytes": record["peak_allocated_bytes"],
                    "peak_reserved_bytes": record["peak_reserved_bytes"],
                    "gpu": env["gpu"], "total_memory_bytes": env["total_memory_bytes"],
                    **allocation, "target_gold_loaded": False})
                records.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                records.flush()
                completed += 1
                total_tokens += result["generated_token_count"]
                print(json.dumps({"event": "record_committed", "rank": args.rank,
                    "cell_key": item["cell_key"], "identity": row["identity"], "completed": completed,
                    "assigned_count": len(work), "generated_tokens": result["generated_token_count"],
                    **allocation}), flush=True)
            elapsed = time.monotonic() - started
            write_json(root / "summary.json", {"status": "RAW_COMPLETE", "completed": completed,
                "assigned_count": len(work), "generated_tokens": total_tokens, "elapsed_seconds": elapsed,
                "worker_gpu_hours": elapsed / 3600, "generated_tokens_per_second": total_tokens / elapsed,
                "rank": args.rank, "world_size": args.world_size, "engineering_synthetic": args.synthetic,
                "oom_count": 0, **allocation, "target_gold_loaded": False, "source": source})
        except BaseException as exc:
            failure = {"status": "ENGINEERING_FAILED", "stage": stage, "exception_type": type(exc).__name__,
                "reason": str(exc), "assignment": item, "completed": completed,
                "elapsed_seconds": time.monotonic() - started,
                "oom_count": int("out of memory" in str(exc).lower()), **allocation, "target_gold_loaded": False}
            if item is not None:
                records.write(json.dumps({**item, **failure, "raw_completion": None,
                    "extraction": {"extraction_status": "engineering_failure", "kind": None, "value": None}}) + "\n")
                records.flush()
            write_json(root / "failure.json", failure)
            raise
        finally:
            if timing is not None:
                timing.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for key in ("inference-dir", "model-dir", "output-dir"):
        result.add_argument("--" + key, type=Path, required=True)
    result.add_argument("--rank", type=int, default=0)
    result.add_argument("--world-size", type=int, choices=(1, 16), default=1)
    result.add_argument("--synthetic", action="store_true")
    result.add_argument("--synthetic-max-new-tokens", type=int, default=64)
    result.add_argument("--synthetic-min-new-tokens", type=int, default=0)
    result.add_argument("--cells", help="synthetic-only comma-separated arm subset")
    result.add_argument("--selection-file", type=Path,
                        help="explicit scheduling subset for a retainable canary or missing-only retry")
    result.add_argument("--source-commit")
    result.add_argument("--gpu-family", choices=("H20", "A100"), default="H20")
    result.add_argument("--packing", type=int, default=1, help="independent workers assigned to the same GPU")
    result.add_argument("--slot", type=int, default=0, help="this worker's zero-based slot on its GPU")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
