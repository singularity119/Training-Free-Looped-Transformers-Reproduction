"""Single eight-A100 supervisor. The four windows share one allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from bootstrap_env import pip_command

ROOT = Path(__file__).resolve().parent


def wait_for_workers(children):
    while True:
        statuses = [child.poll() for child in children]
        failed = [(rank, code) for rank, code in enumerate(statuses) if code not in (0, None)]
        if failed:
            raise RuntimeError(f'workers exited with errors (rank, code): {failed}')
        if all(code == 0 for code in statuses):
            return
        time.sleep(2)


def main():
    if int(os.environ.get("RANK",0)) != 0 or int(os.environ.get("WORLD_SIZE",1)) != 1:
        raise RuntimeError("expected a single Nebula node")
    cfg = json.loads((ROOT/'run.json').read_text())
    import torch
    if torch.cuda.device_count() != 8 or 'L20Z' not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError('eight visible A100 GPUs required')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    assert len(set(devices)) == len(devices) == 8
    logs = Path(cfg['output'])/'attempts'/uuid.uuid4().hex
    logs.mkdir(parents=True)
    children = []
    try:
        for r in range(cfg['workers']):
            worker_dir = logs/f'worker-{r:02d}'
            worker_dir.mkdir()
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=devices[r%8],
                       PYTHONPATH=os.pathsep.join((str(ROOT/'src'),os.environ.get('PYTHONPATH',''))),
                       PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
            with (worker_dir/'run.log').open('w') as log:
                children.append(subprocess.Popen([sys.executable,str(ROOT/'worker.py'),str(r),str(worker_dir)],
                    env=env,stdout=log,stderr=subprocess.STDOUT))
        wait_for_workers(children)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()


if __name__ == '__main__':
    main()
