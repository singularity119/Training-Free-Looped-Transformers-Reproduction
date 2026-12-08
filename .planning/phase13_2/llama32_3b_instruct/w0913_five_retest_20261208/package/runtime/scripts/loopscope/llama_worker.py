"""Frozen four-benchmark Llama acquisition, one process per GPU."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from resume_io import put
from llama_batch import generate_batch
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


def run(root, rank, world):
    cfg = json.loads((root/"config.json").read_text())
    rows = list(map(json.loads,(root/"formal.jsonl").open()))
    assert len(rows)==2143 and world==cfg["cards"]*cfg["packing"]==40 and 0<=rank<world
    assert cfg["batch_size"] == 2 and "A100" in torch.cuda.get_device_name(0)
    batch_size = cfg["batch_size"]
    path = cfg["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
        attn_implementation="eager", local_files_only=True).to("cuda").eval()
    assert model.config.model_type=="llama" and len(model.model.layers)==28
    pairs = ((window, cell) for window in cfg["windows"] for cell in cfg["cells"])
    for ci, (window, cell) in enumerate(pairs):
        group = root/"output"/f"w{window[0]}_{window[1]}"/cell["group_id"]
        group.mkdir(parents=True,exist_ok=True)
        marker = group/"_SUCCESS.json"
        if marker.is_file():
            continue
        count = 0
        for offset in range(rank*batch_size, len(rows), world*batch_size):
            pending = []
            for i in range(offset, min(offset+batch_size, len(rows))):
                count += 1
                dst = group/f"{i:04d}.json"
                if dst.is_file():
                    old = json.loads(dst.read_text())
                    assert old["identity"]==rows[i]["identity"] and old["config"]==cell and old["window"]==window and old["pair_index"]==ci*len(rows)+i
                else:
                    pending.append(i)
            if pending:
                torch.manual_seed(20261104)
                predictions = generate_batch(model, tokenizer, [rows[i] for i in pending], cell, window)
                assert len(predictions) == len(pending)
                for i, pred in zip(pending, predictions):
                    row = rows[i]
                    put(group/f"{i:04d}.json", dict(identity=row["identity"], benchmark=row["benchmark"],
                        task=row.get("task"), stratum=row["stratum"], config=cell, config_name=cell["group_id"],
                        pair_index=ci*len(rows)+i, window=window, model_dir=path, batch_rows=len(pending),
                        target_gold_loaded=False, **pred))
        put(group/f"done-{rank}.json",dict(rows=count))
        if rank==0:
            done=[group/f"done-{k}.json" for k in range(world)]
            while not all(p.is_file() for p in done):
                time.sleep(3)
            assert sum(json.loads(p.read_text())["rows"] for p in done)==len(rows)
            put(marker,dict(config=cell,rows=len(rows),window=window))
        else:
            while not marker.is_file():
                time.sleep(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--rank",type=int,required=True)
    parser.add_argument("--world",type=int,required=True)
    run(**vars(parser.parse_args()))
