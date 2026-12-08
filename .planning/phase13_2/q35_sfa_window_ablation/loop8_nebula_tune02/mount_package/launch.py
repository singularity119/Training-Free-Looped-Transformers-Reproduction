"""Compare independent L20Z concurrency candidates, then resume all eight cells."""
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
                barrier.wait()
                (sync/'go').touch()
                launched = True
            if all(code==0 for code in status):
                break
            time.sleep(1)
        result = dict(status='ok')
        if mode!='formal':
            rows = [json.loads((folder/f'worker-{r:02d}'/'sample.json').read_bytes()) for r in range(ranks)]
            completed = [tuple(pair) for r in rows for pair in r['completed']]
            assert len(completed)==len(set(completed))==(96 if mode=='tune' else 48)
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
    if int(os.environ.get('RANK',0))!=0 or int(os.environ.get('WORLD_SIZE',1))!=1:
        raise ValueError('expected single Nebula MDL node')
    cfg = json.loads((ROOT/'run.json').read_text())
    import torch
    if torch.cuda.device_count() != 8 or 'L20Z' not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError('eight visible L20Z GPUs required')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    assert len(set(devices)) == len(devices) == 8
    local = Path(tempfile.mkdtemp(prefix='q35loop_tune_'))
    logs = Path(cfg['output'])/'attempts'/uuid.uuid4().hex
    logs.mkdir(parents=True)
    os.environ['Q35_LOAD_SLOTS'] = str(local)
    options = [(w,b) for w in range(4,9) for b in (1,2)]
    root = Path(cfg['output'])
    def benchmark(mode, options):
        workload = 'q35-loop-fourbench-'+mode
        def measure(item):
            idx,(w,b),wave_no,barrier=item
            device=devices[(idx + 5*wave_no + (1 if mode=='confirm' else 0))%8]
            row=run_workers(logs/f'{mode}-{w}x{b}',[device],w,b,mode,None,barrier)
            return dict(row,workers_per_gpu=w,batch_size=b,device=device,round=1,wave=wave_no+1,
                        workload_id=workload,gpu_count=1)
        trials=[]
        for wave_no, wave in enumerate(waves(options)):
            barrier=Barrier(len(wave))
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                trials.extend(pool.map(measure,[(i,option,wave_no,barrier) for i,option in enumerate(wave)]))
            if any(r['status']=='failed' for r in trials):
                break
        doc=dict(workload_id=workload,expected_pairs=96 if mode=='tune' else 48,
                 gpu_count=1,rounds=1,trials=trials)
        (root/f'{mode}-trials.json').write_text(json.dumps(doc,indent=2))
        if any(r['status']=='failed' for r in trials):
            raise RuntimeError('calibration worker failed; inspect logs')
        return rank_trials(doc)['ranking']
    with (logs/'gpu-dmon.txt').open('w') as sample:
        try:
            monitor = subprocess.Popen(['nvidia-smi','dmon','-s','pucm','-d','5','-o','DT'],stdout=sample,stderr=subprocess.STDOUT)
        except OSError:
            monitor = None
        try:
            ranked = benchmark('tune',options)
            if not ranked:
                raise RuntimeError('no valid measured configuration')
            near = [(r['workers_per_gpu'],r['batch_size']) for r in ranked
                    if r['pairs_per_gpu_second']>=0.95*ranked[0]['pairs_per_gpu_second']]
            if len(near)>1:
                confirmed = benchmark('confirm',near)
                ranked = confirmed + [r for r in ranked if (r['workers_per_gpu'],r['batch_size']) not in near]
            (root/'ranking.json').write_text(json.dumps(ranked,indent=2))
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
