#!/usr/bin/env python3
"""Phase13 six-arm worker. Default inspect mode is CPU-only and loads no model."""
import argparse
import json
from pathlib import Path
import time

from tflt.loopscope.phase13_runner import (
    ARMS, PANEL_MODES, acquire, assignments, load_panel, load_selected_inputs, prepare_row, selected_cells)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--panel-mode", choices=PANEL_MODES, default="development640")
    p.add_argument("--pairs-json", type=Path,
        help="explicit JSON list of panel_index, identity, cell_key; omitted means all panel pairs")
    p.add_argument("--execute", action="store_true", help="requires separately authorized Gate C")
    for name in ("inference-dir", "gpqa-pool", "model-dir", "output-dir"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--gpu-family", choices=("A100", "H20"), default="A100")
    p.add_argument("--source-commit")
    return p


def run(args):
    panel = load_panel(args.panel, args.panel_mode)
    pairs = None if args.pairs_json is None else json.loads(args.pairs_json.read_text())
    work = assignments(panel, args.world_size, args.rank, pairs)
    if not args.execute:
        print(json.dumps({"mode": "INSPECT_ONLY", "panel_mode": args.panel_mode, "identities": len(panel), "detailed": sum(p["detailed_diagnostic"] for p in panel),
            "arms": list(ARMS), "assigned_generations": len(work), "cells": selected_cells()}))
        return
    required = ["gpqa_pool", "model_dir", "output_dir", "source_commit"]
    if args.panel_mode == "development640":
        required.append("inference_dir")
    if any(getattr(args, key) is None for key in required):
        raise ValueError("execute requires exact input, model, fresh output and source-commit paths")
    from phase12_worker import load_runtime, LayerCalls, persist_record, write_json, interrupt_on_termination
    rows = load_selected_inputs(panel, args.inference_dir, args.gpqa_pool)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "command_args.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "cells": selected_cells(), "assigned_count": len(work), "target_gold_loaded": False,
        "assigned_pairs": [{"panel_index": p["panel_index"], "identity": p["identity"], "cell_key": arm}
                           for p, arm in work]})
    start, completed, tokens, item = time.monotonic(), 0, 0, None
    with interrupt_on_termination():
        try:
            torch, model, tokenizer, env = load_runtime(args.model_dir, args.gpu_family)
            write_json(root / "env.json", env)
            for item, arm in work:
                row = prepare_row(rows[item["panel_index"]], tokenizer)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                began = time.monotonic()
                result = acquire(torch, model, tokenizer, row, arm, LayerCalls)
                torch.cuda.synchronize()
                record = {"schema": "loopscope.phase13.raw.v1", **item, "cell_key": arm,
                    "benchmark": row["benchmark"], "task": row["task"], "status": "OK",
                    "answer_spec": row.get("answer_spec"),
                    "prompt_token_length": len(row["input_ids"]), "input_token_ids": row["input_ids"],
                    "elapsed_seconds": time.monotonic() - began,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()), "target_gold_loaded": False, **result}
                completed += 1
                tokens += result["generated_token_count"]
                persist_record(root, completed, record, {"completed": completed, "assigned_count": len(work),
                    "identity": row["identity"], "cell_key": arm, "generated_tokens": tokens})
                print(json.dumps({"event": "record_committed", "completed": completed, "assigned": len(work)}), flush=True)
            write_json(root / "summary.json", {"status": "RAW_COMPLETE", "completed": completed,
                "assigned_count": len(work), "generated_tokens": tokens, "elapsed_seconds": time.monotonic() - start,
                "oom_count": 0, "target_gold_loaded": False})
        except BaseException as exc:
            write_json(root / "failure.json", {"status": "ENGINEERING_FAILED", "completed": completed,
                "assignment": item, "exception": type(exc).__name__, "reason": str(exc),
                "oom_count": int("out of memory" in str(exc).lower())})
            raise


if __name__ == "__main__":
    run(parser().parse_args())
