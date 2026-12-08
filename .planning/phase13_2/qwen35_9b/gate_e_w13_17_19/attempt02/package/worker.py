"""Publish closed, independently verifiable output chunks for each configuration."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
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
    world = cfg['workers']
    torch.manual_seed(cfg['model_seed'])
    args = SimpleNamespace(checkpoint=cfg['checkpoint'], worker_index=rank,worker_count=world,
        gpu_model='A100',kernel_policy='native',attention_backend='sdpa',output_dir=diagnostics)
    model,tok,_,provenance,_ = setup(args)
    indices = list(range(rank,len(panel),world))
    for wi,start in enumerate(cfg['windows']):
        for ci,cell in enumerate(cfg['cells']):
            directory = Path(cfg['output'])/f'w{start}_{start+4}'/cell['group_id']
            directory.mkdir(parents=True,exist_ok=True)
            base = (wi*len(cfg['cells'])+ci)*len(panel)
            chunks = []
            pending_checks = []
            for off in range(0,len(indices),8):
                members = indices[off:off+8]
                prefix = f'r{rank:02d}-i{members[0]:04d}-'
                path = directory/(prefix+"rows.jsonl")
                source = Path(cfg['source_output'])/f'w{start}_{start+4}'/cell['group_id']/path.name
                if not path.is_file() and source.is_file():
                    data = source.read_bytes()
                    try:
                        records = [json.loads(line) for line in data.split(b'\n') if line]
                        if len(records) != len(members):
                            raise ValueError('incomplete source chunk')
                        for record, i in zip(records, members):
                            verify(record, panel[i], dict(cell, benchmark=panel[i]['benchmark']), start, base+i)
                    except (ValueError, KeyError, IndexError, TypeError):
                        pass
                    else:
                        path.write_bytes(data)
                paths = [path] if path.is_file() else []
                if len(paths)>1:
                    raise RuntimeError('ambiguous resumed chunk')
                if paths:
                    path = paths[0]
                    check_chunk(path, members, panel, cell, start, base)
                else:
                    rows = []
                    for i in members:
                        row = panel[i]
                        method = dict(cell,benchmark=row['benchmark'])
                        r = generate_pair(model,tok,row,method,start,base+i,provenance)
                        verify(r,row,method,start,base+i)
                        rows.append(r)
                    data = ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows).encode()
                    path = directory/(prefix+'rows.jsonl')
                    path.write_bytes(data)
                    pending_checks.append((path, members))
                chunks.append(path.name)
            for path, members in pending_checks:
                check_chunk(path, members, panel, cell, start, base)
            publish_json(directory/f'rank-{rank:02d}.json', dict(rows=len(indices),chunks=chunks))
            if rank==0:
                reports = receipts(directory,world)
                assert sum(r['rows'] for r in reports)==len(panel)
                publish_json(directory/'_SUCCESS.json', dict(window=[start,start+4],
                    config=cell,rows=len(panel),shards=reports))
            else:
                while not (directory/'_SUCCESS.json').exists():
                    time.sleep(3)


if __name__ == '__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
