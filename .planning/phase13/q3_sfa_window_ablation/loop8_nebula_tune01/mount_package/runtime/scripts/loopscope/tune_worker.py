"""Calibrate and resume the four-window Qwen3 Loop panel on an eight-L20Z node."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

from loop_batch import generate
from phase13_gpqa_retest_worker import load_runtime
from resume_io import put, validate, finish_shard
from sfa_worker import panel, COUNTS, MODEL_SEED
from work_queue import WorkQueue

SHARDS = 40


def tune(args, cfg, rows, torch, model, tok):
    specs=cfg['groups'][:2]
    selected=[]
    for bench in COUNTS:
        ordered=sorted((i for i,r in enumerate(rows) if r['bench']==bench),
                       key=lambda i:len(rows[i]['input_ids']))
        selected.extend(ordered[round((len(ordered)-1)*j/5)] for j in range(6))
    # Numeric check for left padding and a held-out answer for both K routes.
    for spec in specs:
        samples=[rows[i] for i in (selected[1],selected[3])][:args.batch]
        actual=generate(torch,model,tok,samples,spec,8)
        for row,rec in zip(samples,actual):
            oracle=generate(torch,model,tok,[row],spec,8)[0]
            if rec['generated_token_ids']!=oracle['generated_token_ids']:
                raise SystemExit(43)
    (args.attempt/f'ready-{args.slot}').touch()
    while not (args.attempt/'go').exists():
        time.sleep(.1)
    start=time.time()
    count=tokens=0
    for spec in specs:
        mine=selected[args.slot::args.workers]
        for off in range(0,len(mine),args.batch):
            batch=[rows[i] for i in mine[off:off+args.batch]]
            records=generate(torch,model,tok,batch,spec,64)
            count+=len(records)
            tokens+=sum(r['generated_token_count'] for r in records)
    torch.cuda.synchronize()
    put(args.attempt/f'sample-{args.slot}.json',dict(start=start,end=time.time(),questions=count,tokens=tokens,
        peak_reserved_bytes=torch.cuda.max_memory_reserved()))


def full(args,cfg,rows,torch,model,tok):
    # SQLite on local disk; one unique queue per full candidate, including OOM fallback.
    queue=WorkQueue(args.attempt.as_posix().replace('/','_'))
    groups=cfg['groups']
    count=len(rows)
    n_batches=(count+args.batch-1)//args.batch
    while True:
        job=queue.claim(len(groups)*n_batches)
        if job is None:
            return
        group_idx, local_batch=divmod(job,n_batches)
        spec=groups[group_idx]
        window,cell=spec['window'],spec['config']
        group=args.root/'output'/f'w{window[0]}_{window[1]}'/cell['group_id']
        batch=list(range(local_batch*args.batch,min((local_batch+1)*args.batch,count)))
        missing=[]
        paths={}
        for i in batch:
            rank=i%SHARDS
            path=group/'records'/f'{rank:03d}'/f'{i:05d}.json'
            paths[i]=path
            relative=path.relative_to(args.root)
            candidates=[path]+[Path(source)/relative for source in cfg['prior_roots']]
            for existing in candidates:
                try:
                    rec=validate(json.loads(existing.read_bytes()),rows[i],cell,group_idx*count+i,rank,window)
                except (FileNotFoundError,ValueError,KeyError,TypeError,IndexError):
                    continue
                if existing!=path:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    put(path,dict(rec,reused_from=str(existing)))
                break
            else:
                missing.append(i)
        if missing:
            torch.manual_seed(MODEL_SEED)
            torch.cuda.manual_seed_all(MODEL_SEED)
            generated=generate(torch,model,tok,[rows[i] for i in missing],spec,8192)
            for i,result in zip(missing,generated):
                meta=dict(rows[i])
                meta['input_token_ids']=meta.pop('input_ids')
                rec=dict(meta,**result,config=cell,group_id=cell['group_id'],window=window,
                         work_index=group_idx*count+i,rank=i%SHARDS,model_seed=MODEL_SEED,
                         target_gold_loaded=False)
                validate(rec,rows[i],cell,group_idx*count+i,i%SHARDS,window)
                paths[i].parent.mkdir(parents=True,exist_ok=True)
                put(paths[i],rec)
        for i in batch:
            rank=i%SHARDS
            if queue.increment(f'rows-{group_idx}-{rank}')!=len(range(rank,count,SHARDS)):
                continue
            def unavailable(i):
                raise RuntimeError(f'final shard assembly could not read committed row {i}')
            finish_shard(group,args.root,rows,cell,group_idx,rank,SHARDS,unavailable,window)
            if queue.increment(f'shards-{group_idx}')==SHARDS:
                shards=[json.loads((group/f'done-{r:03d}.json').read_bytes()) for r in range(SHARDS)]
                if sum(s['rows'] for s in shards)!=count:
                    raise RuntimeError('invalid group coverage')
                put(group/'_SUCCESS.json',dict(group_id=cell['group_id'],config=cell,window=window,
                                                rows=count,benchmark_counts=COUNTS,shards=shards))


def main():
    p=argparse.ArgumentParser()
    for name in ('root','attempt','evidence'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('slot','workers','batch'):
        p.add_argument('--'+name,type=int,required=True)
    p.add_argument('--mode',choices=('tune','full'),required=True)
    a=p.parse_args()
    import torch
    try:
        cfg=json.loads((a.root/'config.json').read_bytes())
        rows=panel(a.root)
        torch,model,tok,env=load_runtime(Path(cfg['model_dir']),'nebula_pytorch260_l20z_cu128','existing_phase13_oss')
        put(a.evidence/f'environment-{a.slot}.json',dict(env,workers_per_gpu=a.workers,batch_size=a.batch))
        (tune if a.mode=='tune' else full)(a,cfg,rows,torch,model,tok)
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        raise SystemExit(42)


if __name__=='__main__':
    main()
