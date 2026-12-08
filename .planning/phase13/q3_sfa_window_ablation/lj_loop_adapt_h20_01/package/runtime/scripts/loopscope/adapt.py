"""Measure a history-anchored grid in bounded waves, then confirm close finalists."""
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from rank_trials import rank_trials
from tune import first_axis, next_axis


def choose(baseline, caps, run, output, workload, expected):
    output = Path(output)
    w0,b0 = baseline
    wm,bm = caps
    workers = first_axis(w0, min(wm,max(8,2*w0)))
    batches = first_axis(b0, min(bm,max(4,2*b0)))
    all_rows = []
    tried = set()
    oom = []
    def measure(options, mode):
        pending = list(options)
        evidence = []
        while pending:
            wave = []
            resident = 0
            while pending and len(wave)<8:
                w,b = pending[0]
                if mode=='tune' and any(w>=a and b>=c for a,c in oom):
                    pending.pop(0)
                    continue
                if wave and resident+w>32:
                    break
                wave.append(pending.pop(0))
                resident+=w
            if not wave:
                continue
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                jobs=[pool.submit(run, mode, w,b,(i+(3 if mode=='confirm' else 0))%8)
                      for i,(w,b) in enumerate(wave)]
                for (w,b), job in zip(wave,jobs):
                    row=job.result()
                    if row['status'] not in ('ok','oom','mismatch'):
                        raise RuntimeError(f'calibration failed for {mode}-{w}x{b}: {row}')
                    if mode=='tune' and row['status']=='oom':
                        oom.append((w,b))
                    evidence.append(dict(row,workers_per_gpu=w,batch_size=b,workload_id=workload+'-'+mode,
                                         gpu_count=1,round=1))
        return evidence
    def rank(rows,mode):
        manifest=dict(workload_id=workload+'-'+mode,expected_pairs=expected[mode],
                      gpu_count=1,rounds=1,trials=rows)
        (output/f'{mode}-trials.json').write_text(json.dumps(manifest,indent=2))
        return rank_trials(manifest)['ranking']
    while True:
        options=[p for p in product(workers,batches) if p not in tried]
        if not options:break
        tried.update(options)
        all_rows.extend(measure(options,'tune'))
        ranked=rank(all_rows,'tune')
        if not ranked:raise RuntimeError('no eligible configuration')
        best=ranked[0]
        workers=next_axis(workers,best['workers_per_gpu'],wm)
        batches=next_axis(batches,best['batch_size'],bm)
    close=[(r['workers_per_gpu'],r['batch_size']) for r in ranked
           if r['pairs_per_gpu_second']>=.95*ranked[0]['pairs_per_gpu_second']]
    if len(close)>1:
        ranked=rank(measure(close,'confirm'),'confirm')+[r for r in ranked if
                (r['workers_per_gpu'],r['batch_size']) not in close]
    (output/'ranking.json').write_text(json.dumps(ranked,indent=2))
    return ranked
