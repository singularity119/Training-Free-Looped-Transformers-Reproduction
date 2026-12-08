"""Frozen four-benchmark Llama acquisition, one process per GPU."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from resume_io import put
from sfa_runtime import make_runtime
from tflt.config import LoopConfig
from tflt.wrapper import looped_model
from tflt.loopscope.phase11_accuracy import termination
from tflt.loopscope.phase11_adapter import generation_forward_context


def generate(model, tokenizer, row, cell, limit=8192, *, window):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": row["user_message"]}],
        tokenize=True, add_generation_prompt=True, date_string="26 Nov 2026",
        return_tensors="pt").to(model.device)
    prompt = ids[0].tolist()
    if len(prompt) + limit > model.config.max_position_embeddings:
        raise ValueError("input exceeds model context")
    runtime = make_runtime(cell, row["benchmark"]) if "m" in cell else None
    wrapper = nullcontext() if cell["policy"] == "native" else looped_model(model,
        LoopConfig(model_alias="llama32_3b", window=(window[0], window[1]-1), k=cell["k"],
                   strategy="damped_euler", cache_strategy="first", decode_mode="full",
                   residual_transform=runtime))
    eos = model.generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    with torch.inference_mode(), wrapper, generation_forward_context(model, runtime,
            row["identity"], prompt, special_ids=tokenizer.all_special_ids, pad_token_id=pad):
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=limit, use_cache=True, do_sample=False, num_beams=1,
            temperature=None, top_p=None, top_k=None, pad_token_id=pad)[0].tolist()
    if result[:len(prompt)] != prompt:
        raise ValueError("prompt prefix changed")
    tokens = result[len(prompt):]
    diagnostics = runtime.compact_summary() if runtime else {}
    if runtime and (diagnostics["fit_count"] != (1 if cell["policy"]=="fixed_t0" else 2)
            or diagnostics["decode_refits"] or not diagnostics["bank_released"]):
        raise ValueError("unexpected SFA fit lifecycle")
    return dict(input_ids=prompt, generated_ids=tokens,
        generated_text=tokenizer.decode(tokens, skip_special_tokens=True),
        raw_generated_text=tokenizer.decode(tokens, skip_special_tokens=False),
        diagnostics=diagnostics, **termination(tokens, eos, limit))


def valid(record, expected):
    if any(record.get(k) != v for k, v in expected.items()) or record.get("target_gold_loaded") is not False:
        raise ValueError("wrong pair or provenance")
    ids, tokens = record["input_ids"], record["generated_ids"]
    eos = [128001, 128008, 128009]
    if not ids or not tokens or any(type(t) is not int or not 0 <= t < 128256 for seq in (ids,tokens) for t in seq):
        raise ValueError("invalid tokens")
    if any(t in eos for t in tokens[:-1]) or not all(isinstance(record[k],str) for k in ("raw_generated_text","generated_text")):
        raise ValueError("invalid generation")
    if any(record.get(k) != v for k,v in termination(tokens,eos,8192).items()):
        raise ValueError("incomplete termination")
    cell, diag = expected["config"], record["diagnostics"]
    if "m" in cell and (diag["fit_count"] != (1 if cell["policy"]=="fixed_t0" else 2) or diag["decode_refits"] or not diag["bank_released"]):
        raise ValueError("invalid SFA lifecycle")


def run(root, rank, world):
    cfg = json.loads((root/"config.json").read_text())
    rows = list(map(json.loads,(root/"formal.jsonl").open()))
    assert len(rows)==2143 and world==cfg["cards"]*cfg["packing"] and 0<=rank<world
    assert len({r["identity"] for r in rows}) == len(rows)
    source = Path(cfg["source_root"])
    old_cfg = json.loads((source/"config.json").read_text())
    assert all(old_cfg[k] == cfg[k] for k in ("model_dir", "window", "cells"))
    assert (source/"formal.jsonl").read_bytes() == (root/"formal.jsonl").read_bytes()
    path = cfg["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
        attn_implementation="eager", local_files_only=True).to("cuda").eval()
    assert model.config.model_type=="llama" and len(model.model.layers)==28
    for ci, cell in enumerate(cfg["cells"]):
        group = root/"output"/"groups"/cell["group_id"]
        group.mkdir(parents=True,exist_ok=True)
        marker = group/"_SUCCESS.json"
        if marker.is_file():
            continue
        reused = generated = 0
        for i in range(rank,len(rows),world):
            row = rows[i]
            dst = group/f"{i:04d}.json"
            expected = dict(identity=row["identity"], benchmark=row["benchmark"], task=row.get("task"),
                stratum=row["stratum"], config=cell, config_name=cell["group_id"],
                pair_index=ci*len(rows)+i, window=cfg["window"], model_dir=path,
                target_gold_loaded=False)
            if dst.is_file():
                valid(json.loads(dst.read_text()), expected)
                continue
            previous = source/"output"/"groups"/cell["group_id"]/dst.name
            if previous.is_file():
                try:
                    prior = json.loads(previous.read_text())
                    valid(prior, expected)
                except (ValueError, KeyError, TypeError, AssertionError):
                    pass
                else:
                    put(dst,prior)
                    reused += 1
                    continue
            torch.manual_seed(20261104)
            pred = generate(model, tokenizer, row, cell, window=cfg["window"])
            record = dict(**expected, **pred)
            valid(record, expected)
            put(dst,record)
            generated += 1
        put(group/f"done-{rank}.json",dict(rows=len(range(rank,len(rows),world)),reused=reused,generated=generated))
        if rank==0:
            done=[group/f"done-{k}.json" for k in range(world)]
            while not all(p.is_file() for p in done):
                time.sleep(3)
            assert sum(json.loads(p.read_text())["rows"] for p in done)==len(rows)
            put(marker,dict(config=cell,rows=len(rows),window=cfg["window"]))
        else:
            while not marker.is_file():
                time.sleep(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--rank",type=int,required=True)
    parser.add_argument("--world",type=int,required=True)
    run(**vars(parser.parse_args()))
