"""Publish closed, independently verifiable output chunks for each configuration."""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import torch
from evaluation_worker import generate_pair
from evaluation_setup import setup
from verify import verify
from tflt.loopscope.phase13_2.evaluation_contract import read_panel

ROOT = Path(__file__).resolve().parent
sha = lambda data: hashlib.sha256(data).hexdigest()


def receipts(directory, world):
    files = [directory/f'rank-{r:02d}.json' for r in range(world)]
    while True:
        try:
            return [json.loads(f.read_bytes()) for f in files]
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(3)


def run(rank, diagnostics):
    cfg = json.loads((ROOT/'run.json').read_bytes())
    panel_path = ROOT/'formal.jsonl'
    assert sha(panel_path.read_bytes()) == cfg['panel_sha256']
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
            for off in range(0,len(indices),8):
                members = indices[off:off+8]
                prefix = f'r{rank:02d}-i{members[0]:04d}-'
                paths = list(directory.glob(prefix+'*.jsonl'))
                valid = [p for p in paths if sha(p.read_bytes())==p.stem[len(prefix):]]
                if len(valid)>1:
                    raise RuntimeError('ambiguous resumed chunk')
                if valid:
                    path = valid[0]
                    rows = list(map(json.loads,path.open()))
                    assert len(rows)==len(members)
                    for r,i in zip(rows,members):
                        verify(r,panel[i],dict(cell,benchmark=panel[i]['benchmark']),start,base+i)
                else:
                    rows = []
                    for i in members:
                        row = panel[i]
                        method = dict(cell,benchmark=row['benchmark'])
                        r = generate_pair(model,tok,row,method,start,base+i,provenance)
                        verify(r,row,method,start,base+i)
                        rows.append(r)
                    data = ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows).encode()
                    path = directory/(prefix+sha(data)+'.jsonl')
                    path.write_bytes(data)
                    if sha(path.read_bytes()) != sha(data):
                        raise IOError(f'output readback failed {path}')
                chunks.append(path.name)
            (directory/f'rank-{rank:02d}.json').write_text(json.dumps(dict(rows=len(indices),chunks=chunks)))
            if rank==0:
                reports = receipts(directory,world)
                assert sum(r['rows'] for r in reports)==len(panel)
                (directory/'_SUCCESS.json').write_text(json.dumps(dict(window=[start,start+4],
                    config=cell,rows=len(panel),shards=reports)))
            else:
                while not (directory/'_SUCCESS.json').exists():
                    time.sleep(3)


if __name__ == '__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
