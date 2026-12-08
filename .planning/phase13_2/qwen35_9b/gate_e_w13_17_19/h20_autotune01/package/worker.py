"""Publish closed, independently verifiable output chunks for each configuration."""
import json
from pathlib import Path
import sys
import os
from batch_generate import generate
from tuning import exercise
import time
from types import SimpleNamespace
from resume_chunks import assignment, recover
import torch
from evaluation_worker import generate_pair
from evaluation_setup import setup
from storage_checks import read_chunk, publish_json
from verify import verify
from tflt.loopscope.phase13_2.evaluation_contract import read_panel

ROOT = Path(__file__).resolve().parent


def receipts(directory, world):
    files = [directory/f'rank-{r:02d}.json' for r in range(world)]
    while True:
        try:
            return [json.loads(f.read_bytes()) for f in files]
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(3)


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
        gpu_model='H20',kernel_policy='native',attention_backend='sdpa',output_dir=diagnostics)
    model,tok,_,provenance,_ = setup(args)
    if os.environ['MODE']=='tune':
        report = exercise(model,tok,panel,cfg,provenance,diagnostics.parent,rank,per_gpu,batch)
        (diagnostics/'sample.json').write_text(json.dumps(report))
        return
    work = list(assignment(rank, len(panel),per_gpu))
    for wi,start in enumerate(cfg['windows']):
        for ci,cell in enumerate(cfg['cells']):
            directory = Path(cfg['output'])/f'w{start}_{start+4}'/cell['group_id']
            directory.mkdir(parents=True,exist_ok=True)
            base = (wi*len(cfg['cells'])+ci)*len(panel)
            chunks = []
            pending_checks = []
            source = Path(cfg['source_output'])/f'w{start}_{start+4}'/cell['group_id']
            reused = 0
            def validate(record, i):
                verify(record, panel[i], dict(cell, benchmark=panel[i]['benchmark']), start, base+i)
            for name, members in work:
                path = directory/name
                rows = recover(path, members, base, validate)
                if len(rows) < len(members):
                    rows.update(recover(source/name, members, base, validate))
                reused += len(rows)
                missing = [i for i in members if i not in rows]
                for off in range(0,len(missing),batch):
                    selected = missing[off:off+batch]
                    predictions = generate(model,tok,[panel[i] for i in selected],cell,start,
                                           [base+i for i in selected],provenance)
                    for i,record in zip(selected,predictions):
                        validate(record,i)
                        rows[i] = record
                data = ''.join(json.dumps(rows[i],ensure_ascii=False,allow_nan=False)+'\n' for i in members)
                path.write_bytes(data.encode())
                pending_checks.append((path,members))
                chunks.append(path.name)
            for path, members in pending_checks:
                check_chunk(path, members, panel, cell, start, base)
            barrier = diagnostics.parent/'completion'/cell['group_id']
            barrier.mkdir(parents=True,exist_ok=True)
            publish_json(barrier/f'rank-{rank:02d}.json', dict(rows=sum(len(group) for _,group in work),reused=reused,chunks=chunks))
            if rank==0:
                reports = receipts(barrier,world)
                assert sum(r['rows'] for r in reports)==len(panel)
                publish_json(directory/'_SUCCESS.json', dict(window=[start,start+4],
                    config=cell,rows=len(panel),shards=reports))
                publish_json(barrier/'done.json',dict(rows=len(panel)))
            else:
                while not (barrier/'done.json').exists():
                    time.sleep(3)


if __name__ == '__main__':
    try:
        run(int(sys.argv[1]),Path(sys.argv[2]))
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        sys.exit(42)
