"""Compare identical question/configuration workloads before full-length production."""
import os
import json
from pathlib import Path
import time
from batch_generate import generate
from preflight import render
from evaluation_worker import managers
from contextlib import nullcontext
from tflt.loopscope.phase13_2.preflight_generation import native_generate


def exercise(model,tok,panel,cfg,provenance,logs,slot,workers,batch):
    import torch
    start = cfg['windows'][0]
    cells = cfg['cells']
    by_bench = {}
    for i,row in enumerate(panel):
        by_bench.setdefault(row['benchmark'],[]).append(i)
    assert len(by_bench)==4
    indices = [group[round(q*(len(group)-1)/31)] for q in range(32) for group in by_bench.values()]
    budget = 64
    if os.environ['MODE']=='confirm':
        budget=8192
        indices = []
        for group in by_bench.values():
            ordered = sorted(group,key=lambda i:len(panel[i]['user_message']))
            indices.extend(ordered[round(q*(len(ordered)-1)/31)] for q in range(32))
    # Short unpadded oracle on the same two prompts, including independent SFA seeds.
    for cell in cells:
        pair = indices[:batch]
        rows = [panel[i] for i in pair]
        outputs = generate(model,tok,rows,cell,start,pair,provenance,4)
        for row,output in zip(rows,outputs):
            ids = render(tok,row['user_message'],'cuda')
            method = dict(cell,benchmark=row['benchmark'])
            _,adapter,context = managers(model,tok,ids,method,start,row['identity'])
            with context, adapter if adapter else nullcontext():
                expected,_ = native_generate(model,ids,torch.ones_like(ids),max_new_tokens=4,eos_id=248046,pad_id=248044)
            if expected['generated_ids'] != output['generated_ids']:
                raise SystemExit(43)
    sync = Path(os.environ['SYNC'])
    (sync/f'ready-{slot}').touch()
    while not (sync/'go').exists():
        time.sleep(.1)
    begun = time.time()
    tokens = 0
    completed = []
    mine = indices[slot::workers]
    for cell in cells:
        for off in range(0,len(mine),batch):
            selected = mine[off:off+batch]
            results = generate(model,tok,[panel[i] for i in selected],cell,start,selected,provenance,budget)
            tokens += sum(len(o['generated_ids']) for o in results)
            completed.extend((cell['group_id'], r['identity']) for r in results)
    return dict(start=begun,end=time.time(),tokens=tokens,completed=completed)
