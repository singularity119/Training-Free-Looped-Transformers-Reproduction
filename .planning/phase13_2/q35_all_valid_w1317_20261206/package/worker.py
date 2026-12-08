import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from batch_generate import generate
from evaluation_setup import setup
from storage_checks import publish_json, read_chunk
from tflt.loopscope.phase13_2.evaluation_contract import read_panel
from tune_grid import loading_slot
from verify import verify

ROOT = Path(__file__).resolve().parent

def run(rank, diag):
    c = json.loads((ROOT/"run.json").read_bytes())
    panel = read_panel(ROOT/"formal.jsonl")
    world = c["workers_per_gpu"] * c["gpus"]
    batch = c["batch_size"]
    assert 0 <= rank < world == 40 and batch == 2 and c["window"] == [13,17]
    torch.manual_seed(c["model_seed"])
    args = SimpleNamespace(checkpoint=c["checkpoint"], worker_index=rank, worker_count=world,
                           gpu_model="L20Z", kernel_policy="native", attention_backend="sdpa", output_dir=diag)
    with loading_slot(os.environ["Q35_LOAD_SLOTS"], rank):
        model,tok,_,provenance,_ = setup(args)
    for g,cell in enumerate(c["cells"]):
        folder = Path(c["output"])/"w13_17"/cell["group_id"]
        folder.mkdir(parents=True,exist_ok=True)
        total = 0
        chunks = []
        for off in range(rank*batch,len(panel),world*batch):
            rows=panel[off:off+batch]
            path=folder/f"batch-{off:05d}.jsonl"
            indices=[g*len(panel)+off+i for i in range(len(rows))]
            if not path.exists():
                recs=generate(model,tok,rows,cell,13,indices,provenance)
                path.write_bytes(b"".join((json.dumps(r,allow_nan=False,ensure_ascii=False)+"\n").encode() for r in recs))
            for r,row,idx in zip(read_chunk(path,len(rows)),rows,indices):
                verify(r,row,dict(cell,benchmark=row["benchmark"]),13,idx)
                assert r["spectral"]["prefill_scope"] == "all_valid_non_special"
            total += len(rows)
            chunks.append(path.name)
        publish_json(folder/f"rank-{rank:02d}.json",dict(rows=total,chunks=chunks))
        marker = folder/"_SUCCESS.json"
        if rank == 0:
            paths=[folder/f"rank-{i:02d}.json" for i in range(world)]
            while not all(p.exists() for p in paths):
                time.sleep(2)
            shards=[read_chunk(p,1)[0] for p in paths]
            assert sum(s["rows"] for s in shards)==len(panel)
            publish_json(marker,dict(window=c["window"],config=cell,rows=len(panel),shards=shards,
                                     prefill_scope=c["prefill_scope"]))
        else:
            while not marker.exists():
                time.sleep(2)

if __name__=="__main__":
    run(int(sys.argv[1]),Path(sys.argv[2]))
