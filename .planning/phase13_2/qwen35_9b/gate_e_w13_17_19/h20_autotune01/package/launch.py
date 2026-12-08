"""Single eight-A100 supervisor. The four windows share one allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from bootstrap_env import pip_command

ROOT = Path(__file__).resolve().parent


def run_workers(folder,devices,per_gpu,batch,mode,deps):
    folder.mkdir(parents=True)
    ranks = per_gpu*len(devices)
    children = []
    try:
        for rank in range(ranks):
            dest = folder/f'worker-{rank:02d}'
            dest.mkdir()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank%len(devices)],
                       PYTHONPATH=os.pathsep.join((str(deps),str(ROOT/'src'))),
                       PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                       PER_GPU=str(per_gpu),BATCH=str(batch),MODE=mode)
            with (dest/'run.log').open('w') as log:
                children.append(subprocess.Popen([sys.executable,str(ROOT/'worker.py'),str(rank),str(dest)],
                    env=env,stdout=log,stderr=subprocess.STDOUT))
        launched = False
        while True:
            status = [p.poll() for p in children]
            failed = [code for code in status if code not in (0,None)]
            if failed:
                return dict(status='oom' if all(code==42 for code in failed) else 'failed',exit_codes=failed)
            if mode=='tune' and not launched and all((folder/f'ready-{r}').exists() for r in range(ranks)):
                (folder/'go').touch()
                launched = True
            if all(code==0 for code in status):
                break
            time.sleep(1)
        result = dict(status='success')
        if mode=='tune':
            rows = [json.loads(p.read_text()) for p in folder.glob('worker-*/sample.json')]
            assert len(rows)==ranks and sum(r['questions'] for r in rows)==96
            seconds = max(r['end'] for r in rows)-min(r['start'] for r in rows)
            result.update(seconds=seconds,questions_per_second=96/seconds,
                          tokens_per_second=sum(r['tokens'] for r in rows)/seconds)
        return result
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()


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
    deps = Path(tempfile.mkdtemp(prefix='q35ab_deps_'))
    subprocess.run(pip_command(sys.executable,deps,ROOT/'requirements_gpu.txt'),check=True)
    logs = Path(cfg['output'])/'attempts'/uuid.uuid4().hex
    logs.mkdir(parents=True)
    options = [(w,b) for w in range(1,5) for b in (1,2)]
    def measure(item):
        index,(w,b) = item
        data = run_workers(logs/f'tune-{w}x{b}',[devices[index]],w,b,'tune',deps)
        return dict(data,workers_per_gpu=w,batch=b,device=devices[index])
    with (logs/'gpu-dmon.txt').open('w') as sample:
        monitor = subprocess.Popen(['nvidia-smi','dmon','-s','pucm','-d','5','-o','DT'],
                                   stdout=sample,stderr=subprocess.STDOUT)
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                report = list(pool.map(measure,enumerate(options)))
            root = Path(cfg['output'])
            (root/'tuning-results.json').write_text(json.dumps(report,indent=2))
            candidates = sorted((r for r in report if r['status']=='success'),
                                key=lambda r:r['questions_per_second'],reverse=True)
            for candidate in candidates:
                w,b = candidate['workers_per_gpu'],candidate['batch']
                (root/'selected.json').write_text(json.dumps(candidate))
                outcome = run_workers(logs/f'production-{w}x{b}',devices,w,b,'formal',deps)
                if outcome['status']=='success':
                    return
                if outcome['status']!='oom':
                    raise RuntimeError(f'formal evaluation failed: {outcome}')
            raise RuntimeError('no configuration completed formal evaluation')
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == '__main__':
    main()
