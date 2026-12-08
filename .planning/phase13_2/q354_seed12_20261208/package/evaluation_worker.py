#!/usr/bin/env python3
"""Gate E batch-one native/SDPA generation and bounded runtime admission.

Only prompt-only formal inputs are read. Each finished pair is written once;
truncation and parser failures do not cause regeneration.
"""
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import time

from evaluation_setup import setup
from preflight import memory, render, write_json


def validate_record(record, row, cell, start, pair_index):
    expected = dict(identity=row["identity"], config_name=cell["group_id"],
                    config=cell,
                    window=[start, start + 4], pair_index=pair_index,
                    kernel_policy="native_torch", attention_backend="sdpa",
                    target_gold_loaded=False, max_new_tokens=8192)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("record identity/runtime differs from frozen pair")
    generated = record["generated_ids"]
    if not generated or len(generated) > 8192 or any(type(x) is not int for x in generated):
        raise ValueError("invalid generated tokens")
    ended = generated[-1] == 248046
    if (record["truncated"] != (not ended) or
            record["stop_reason"] != ("eos" if ended else "max_new_tokens") or
            (not ended and len(generated) != 8192)):
        raise ValueError("invalid generation termination")
    if not isinstance(record["generated_text"], str) or not record["input_ids"]:
        raise ValueError("incomplete prediction")
    return record


def compact_lifecycle(report):
    forwards = report["forwards"]
    return {"prefill_count": report["prefill_count"], "decode_count": report["decode_count"],
            "first_forward": forwards[0], "last_forward": forwards[-1]}


def managers(model, tokenizer, ids, cell, start, identity):
    from tflt.loopscope.phase13_2.spectral import (
        SpectralWindowAdapter, generation_forward_context)
    from sfa_runtime import SFARuntime
    runtime = None
    if cell["policy"] != "loop":
        runtime = SFARuntime(cell["policy"], cell["k"], cell["strength"], cell["m"],
                             cell["benchmark"], base_seed=cell["sfa_base_seed"])
    adapter = (None if cell["policy"] == "native" else
               SpectralWindowAdapter(model, start, cell, runtime))
    context = generation_forward_context(model, runtime, identity, ids[0].tolist(),
        special_ids=tokenizer.all_special_ids, pad_token_id=248044)
    return runtime, adapter, context


def generate_pair(model, tokenizer, row, cell, start, pair_index, provenance):
    import torch
    from tflt.loopscope.phase13_2.preflight_generation import native_generate
    from tflt.loopscope.phase13_2.probe import _reset_native_state
    ids = render(tokenizer, row["user_message"], "cuda")
    runtime, adapter, context = managers(model, tokenizer, ids, cell, start, row["identity"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begun = time.monotonic()
    try:
        with context as lifecycle, adapter if adapter is not None else nullcontext():
            generated, _ = native_generate(model, ids, torch.ones_like(ids),
                max_new_tokens=8192, eos_id=248046, pad_id=248044)
        resources = memory(torch)
        seconds = time.monotonic() - begun
        tokens = generated["generated_ids"]
        result = {"schema_version": 1, "identity": row["identity"],
            "benchmark": row["benchmark"], "stratum": row["stratum"], "task": row.get("task"),
            "config_name": cell["group_id"], "config": cell,
            "window": [start, start + 4], "pair_index": pair_index,
            "kernel_policy": "native_torch", "attention_backend": "sdpa",
            "input_ids": ids[0].tolist(), "generated_ids": tokens,
            "generated_text": tokenizer.decode(tokens, skip_special_tokens=True,
                clean_up_tokenization_spaces=False),
            "raw_generated_text": tokenizer.decode(tokens, skip_special_tokens=False,
                clean_up_tokenization_spaces=False),
            "truncated": generated["truncated"], "stop_reason": generated["stop_reason"],
            "terminal_token_id": generated["terminal_token_id"], "max_new_tokens": 8192,
            "lifecycle": compact_lifecycle(lifecycle),
            "spectral": None if runtime is None else runtime.compact_summary(),
            "resources": {**resources, "generation_seconds": seconds,
                "tokens_per_second": len(tokens) / seconds, "generated_tokens": len(tokens),
                "prompt_tokens": ids.shape[1], "measured_cache_tokens": ids.shape[1] + len(tokens) - 1,
                "oom_count": 0, "batch_size": 1},
            "provenance": provenance, "target_gold_loaded": False}
        return validate_record(result, row, cell, start, pair_index)
    finally:
        _reset_native_state(model)
        gc.collect()


