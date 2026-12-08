"""Publish closed, independently verifiable output chunks for each configuration."""
import json
from pathlib import Path
import sys
import os
from batch_generate import generate
from tuning import exercise
import time
from types import SimpleNamespace
from resume_chunks import original_chunks, recover
from work_queue import claim, acknowledge
from tune_grid import loading_slot
import sqlite3
import torch
from evaluation_worker import generate_pair
from evaluation_setup import setup
from storage_checks import read_chunk, publish_json
from verify import verify
from tflt.loopscope.phase13_2.evaluation_contract import read_panel

ROOT = Path(__file__).resolve().parent


def check_chunk(path, members, panel, cell, start, base):
    rows = read_chunk(path, len(members))
    for record, i in zip(rows, members):
        verify(record, panel[i], dict(cell, benchmark=panel[i]['benchmark']), start, base+i)


def run(rank, diagnostics):
    cfg = json.loads((ROOT/'run.json').read_bytes())
    panel_path = ROOT/'formal.jsonl'
    panel = read_panel(panel_path)
    per_gpu = int(os.environ['PER_GPU'])
    batch = int(os.environ['BATCH'])
    world = 8 * per_gpu
    torch.manual_seed(cfg['model_seed'])
    args = SimpleNamespace(checkpoint=cfg['checkpoint'], worker_index=rank,worker_count=world,
        gpu_model='A100',kernel_policy='native',attention_backend='sdpa',output_dir=diagnostics)
    with loading_slot(os.environ['Q35_LOAD_SLOTS'],rank):
        model,tok,_,provenance,_ = setup(args)
    if os.environ['MODE'] in ('tune','confirm'):
        report = exercise(model,tok,panel,cfg,provenance,diagnostics.parent,rank,per_gpu,batch)
        (diagnostics/'sample.json').write_text(json.dumps(report))
        return
    chunks = list(original_chunks(len(panel)))
    db = sqlite3.connect(os.environ['WORK_QUEUE'],timeout=60)
    groups = [(start,cell) for start in cfg['windows'] for cell in cfg['cells']]
    while True:
        item = claim(db)
        if item is None:
            break
        gid, chunk = item
        start, cell = groups[gid]
        base = gid * len(panel)
        name, members = chunks[chunk]
        subdir = Path(f'w{start}_{start+4}') / cell['group_id']
        directory = Path(cfg['output'])/subdir
        directory.mkdir(parents=True,exist_ok=True)
        path = directory/name
        def validate(record, i):
            verify(record,panel[i],dict(cell,benchmark=panel[i]['benchmark']),start,base+i)
            if record['provenance']['checkpoint'] not in (cfg['checkpoint'],cfg['legacy_checkpoint_alias']):
                raise ValueError('different model source')
        rows = recover(path,members,base,validate)
        if len(rows) != len(members):
            for source in cfg['source_outputs']:
                if len(rows)==len(members): break
                for i,r in recover(Path(source)/subdir/name,members,base,validate).items():
                    rows.setdefault(i,r)
            missing = [i for i in members if i not in rows]
            for off in range(0,len(missing),batch):
                picked = missing[off:off+batch]
                results = generate(model,tok,[panel[i] for i in picked],cell,start,[base+i for i in picked],provenance)
                for i,r in zip(picked,results):
                    validate(r,i)
                    rows[i] = r
            path.write_bytes(b''.join((json.dumps(rows[i],ensure_ascii=False,allow_nan=False)+'\n').encode() for i in members))
        check_chunk(path,members,panel,cell,start,base)
        if acknowledge(db,gid,chunk):
            reports=[]
            for old_rank in range(32):
                part=[(n,ids) for n,ids in chunks if ids[0]%32==old_rank]
                rep=dict(rows=sum(len(ids) for _,ids in part),chunks=[n for n,_ in part])
                publish_json(directory/f'rank-{old_rank:02d}.json',rep)
                reports.append(rep)
            assert sum(rep['rows'] for rep in reports)==len(panel)
            publish_json(directory/'_SUCCESS.json',dict(window=[start,start+4],config=cell,rows=len(panel),shards=reports))
    db.close()


if __name__ == '__main__':
    try:
        run(int(sys.argv[1]),Path(sys.argv[2]))
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        sys.exit(42)
