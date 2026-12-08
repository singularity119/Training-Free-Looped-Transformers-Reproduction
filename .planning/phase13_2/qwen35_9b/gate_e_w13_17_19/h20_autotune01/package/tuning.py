"""Compare identical question/configuration workloads before full-length production."""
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
    cells = [next(c for c in cfg['cells'] if c['policy']==policy and
                  (policy!='loop' or c['k']==3)) for policy in ('native','loop','fixed_t0','current_t')]
    by_bench = {}
    for i,row in enumerate(panel):
        by_bench.setdefault(row['benchmark'],[]).append(i)
    assert len(by_bench)==4
    indices = [group[round(q*(len(group)-1)/5)] for q in range(6) for group in by_bench.values()]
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
                raise RuntimeError('short greedy oracle mismatch')
    (logs/f'ready-{slot}').touch()
    while not (logs/'go').exists():
        time.sleep(.1)
    begun = time.time()
    tokens = count = 0
    mine = indices[slot::workers]
    for cell in cells:
        for off in range(0,len(mine),batch):
            selected = mine[off:off+batch]
            results = generate(model,tok,[panel[i] for i in selected],cell,start,selected,provenance,64)
            tokens += sum(len(o['generated_ids']) for o in results)
            count += len(results)
    return dict(start=begun,end=time.time(),tokens=tokens,questions=count)
