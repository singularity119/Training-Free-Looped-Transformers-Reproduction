"""Compare independent A100 concurrency candidates, then resume all eight cells."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from rank_trials import rank_trials
from resume_chunks import original_chunks
from work_queue import initialize
from tune_grid import waves, memory_events
from threading import Barrier
from adapt import choose
from bootstrap_env import pip_command

ROOT = Path(__file__).resolve().parent


def run_workers(folder,devices,per_gpu,batch,mode,queue_path,barrier=None):
    children = []
    arrived = False
    try:
        sync = Path(tempfile.mkdtemp(prefix='q35tune_sync_'))
        folder.mkdir(parents=True)
        ranks = per_gpu*len(devices)
        memory_before = memory_events()
        for rank in range(ranks):
            dest = folder/f'worker-{rank:02d}'
            dest.mkdir()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank%len(devices)],
                       PYTHONPATH=os.pathsep.join((str(ROOT/'src'),os.environ.get('PYTHONPATH',''))),
                       SYNC=str(sync),WORK_QUEUE=str(queue_path),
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
                return dict(status='oom' if all(c==42 for c in failed) else 'mismatch' if all(c==43 for c in failed) else 'failed',exit_codes=failed, host_memory_before=memory_before,host_memory_after=memory_events())
            if mode!='formal' and not launched and all((sync/f'ready-{r}').exists() for r in range(ranks)):
                arrived = True
                if barrier is not None: barrier.wait()
                (sync/'go').touch()
                launched = True
            if all(code==0 for code in status):
                break
            time.sleep(1)
        result = dict(status='ok')
        if mode!='formal':
            rows = [json.loads((folder/f'worker-{r:02d}'/'sample.json').read_bytes()) for r in range(ranks)]
            completed = [tuple(pair) for r in rows for pair in r['completed']]
            assert len(completed)==len(set(completed))==256
            seconds = max(r['end'] for r in rows)-min(r['start'] for r in rows)
            result.update(wall_seconds=seconds,completed_pairs=len(completed),correctness_passed=True,
                          generated_tokens=sum(r['tokens'] for r in rows))
        return result
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()
        if barrier is not None and not arrived:
            barrier.wait()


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
    if torch.cuda.device_count() != 8 or 'A100' not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError('eight visible A100 GPUs required')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    assert len(set(devices)) == len(devices) == 8
    local = Path(tempfile.mkdtemp(prefix='q35loop_tune_'))
    deps = local/'deps'
    subprocess.run(pip_command(sys.executable,deps,ROOT/'requirements_gpu.txt'),check=True)
    os.environ['PYTHONPATH']=str(deps)+os.pathsep+os.environ.get('PYTHONPATH','')
    logs = Path(cfg['output'])/'attempts'/uuid.uuid4().hex
    logs.mkdir(parents=True)
    os.environ['Q35_LOAD_SLOTS'] = str(local)
    root=Path(cfg['output'])
    def measure(mode,w,b,i):
        return run_workers(logs/f'{mode}-{w}x{b}',[devices[i]],w,b,mode,None)
    with (logs/'gpu-dmon.txt').open('w') as sample:
        try:
            monitor = subprocess.Popen(['nvidia-smi','dmon','-s','pucm','-d','5','-o','DT'],stdout=sample,stderr=subprocess.STDOUT)
        except OSError:
            monitor = None
        try:
            ranked=choose(cfg['baseline'],cfg['search_caps'],measure,root,'q35-loop4bench',dict(tune=256,confirm=256))
            for candidate in ranked:
                w,b = candidate['workers_per_gpu'],candidate['batch_size']
                (root/'selected.json').write_text(json.dumps(candidate))
                queue = local/f'q-{w}-{b}.sqlite'
                initialize(queue,len(cfg['windows'])*len(cfg['cells']),len(list(original_chunks(2143))))
                outcome = run_workers(logs/f'production-{w}x{b}',devices,w,b,'formal',queue)
                if outcome['status']=='ok':
                    for start in cfg['windows']:
                        for cell in cfg['cells']:
                            receipt=json.loads((root/f'w{start}_{start+4}'/cell['group_id']/'_SUCCESS.json').read_bytes())
                            assert receipt['config']==cell and receipt['rows']==2143 and receipt['window']==[start,start+4]
                    return
                if outcome['status']!='oom':
                    raise RuntimeError(f'formal evaluation failed: {outcome}')
            raise RuntimeError('no configuration completed formal evaluation')
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()


if __name__ == '__main__':
    main()
