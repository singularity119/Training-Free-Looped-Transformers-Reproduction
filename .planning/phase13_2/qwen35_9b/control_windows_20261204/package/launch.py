"""Single eight-H20 supervisor. The four windows share one allocation."""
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
    if 'RANK' in os.environ:
        rank, local, world, local_world = (int(os.environ[k]) for k in
            ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE'))
        if not (world == local_world == 8 and 0 <= rank == local < 8):
            raise ValueError('expected a single eight-GPU node')
        if rank:
            return
    cfg = json.loads((ROOT/'run.json').read_text())
    import torch
    if torch.cuda.device_count() != 8 or 'H20' not in torch.cuda.get_device_name(0):
        raise RuntimeError('eight visible H20 GPUs required')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    assert len(set(devices)) == len(devices) == 8
    if cfg['workers_per_gpu'] != 3 or cfg['workers'] != 3 * len(devices):
        raise ValueError('expected 3 workers per GPU, 24 total')
    deps = Path(tempfile.mkdtemp(prefix='q35ab_deps_'))
    subprocess.run(pip_command(sys.executable,deps,ROOT/'requirements_gpu.txt'),check=True)
    logs = Path(cfg['output'])/'attempts'/uuid.uuid4().hex
    logs.mkdir(parents=True)
    children = []
    try:
        for r in range(cfg['workers']):
            worker_dir = logs/f'worker-{r:02d}'
            worker_dir.mkdir()
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=devices[r%8],
                       PYTHONPATH=os.pathsep.join((str(deps),str(ROOT/'src'))),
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
