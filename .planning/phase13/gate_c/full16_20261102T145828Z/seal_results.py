"""Seal frozen blind extraction after complete independent record validation."""
import collections
import datetime
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OUT=ROOT/'verification'
summary=json.loads((OUT/'summary.json').read_text())
assert summary['expected_pairs']==summary['valid_pairs']==3840
assert summary['missing_pairs']==summary['invalid_records']==0
attempts=[BASE/'canary1_20261102T102729Z',BASE/'packing4_20261102T111103Z',ROOT/'shard0',ROOT/'shard1']
records=[];workers=[];cost=[];gpu_peaks=[]
versions=None
for attempt in attempts:
    read=attempt/'readback'
    inventory=json.loads((read/'bootstrap/input_inventory.json').read_text())
    assert inventory['input_count']==640 and inventory['target_gold_loaded'] is False
    commands=json.loads((read/'bootstrap/commands.json').read_text())
    gpu_by_rank={x['rank']:x['gpu_index'] for x in commands}
    config=json.loads((attempt/'experiment.json').read_text())
    assert config['source_commit']=='bf308cecf7551a66615523d5b446416d57549d9b'
    complete=json.loads((read/'attempt_complete.json').read_text())
    assert complete['pair_count']==len(json.loads((attempt/'pairs.json').read_text()))
    peak_by_worker={}
    for worker in sorted((read/'runs').glob('worker-*')):
        env=json.loads((worker/'env.json').read_text())
        assert env['gpu']=='NVIDIA A100-SXM4-80GB' and env['dtype']=='torch.bfloat16'
        actual=(env['versions'],env['cuda'],env['model_dir'])
        if versions is None:versions=actual
        assert versions==actual
        stat=json.loads((worker/'summary.json').read_text())
        assert stat['status']=='RAW_COMPLETE' and stat['completed']==stat['assigned_count'] and stat['oom_count']==0
        workers.append({'attempt':str(attempt),'worker':worker.name,'summary':stat,'env':env})
        peak=0
        for path in sorted((worker/'records').glob('*.jsonl')):
            r=json.loads(path.read_text());peak=max(peak,r['peak_reserved_bytes'])
            records.append((r,path,attempt))
        peak_by_worker[int(worker.name.split('-')[1])]=peak
    groups=collections.defaultdict(int)
    for rank,peak in peak_by_worker.items():groups[gpu_by_rank[rank]]+=peak
    gpu_peaks.append({'attempt':str(attempt),'sum_worker_peak_reserved_bytes_by_gpu':dict(groups),
        'interpretation':'Sum of individual process maxima; conservative allocator bound, not measured simultaneous whole-device usage; excludes CUDA context/non-PyTorch allocations.'})
    snap=json.loads((attempt/'monitor/latest.json').read_text())
    start=datetime.datetime.fromisoformat(snap['trainingStartTime']);end=datetime.datetime.fromisoformat(snap['trainingEndTime'])
    cost.append({'attempt':str(attempt),'job_id':snap['job_id'],'start_Asia_Shanghai':snap['trainingStartTime'],
        'end_Asia_Shanghai':snap['trainingEndTime'],'allocated_gpus':config['allocated_gpus'],
        'active_gpus':len(config['active_gpu_indices']),'packing':config['packing'],
        'platform_seconds':(end-start).total_seconds(),
        'allocated_gpu_hours':(end-start).total_seconds()*config['allocated_gpus']/3600,
        'program_seconds':complete['elapsed_seconds']})
assert len(records)==3840 and len({(r['panel_index'],r['cell_key']) for r,_,_ in records})==3840
cells=collections.defaultdict(lambda:dict(records=0,parse_failures=0,truncated=0,tokens=0,detailed=0))
with (OUT/'blind_extractions.jsonl').open('x') as f:
    for r,path,attempt in sorted(records,key=lambda t:(t[0]['panel_index'],t[0]['cell_key'])):
        c=cells[r['stratum']+' / '+r['cell_key']];c['records']+=1
        c['parse_failures']+=r['extraction']['extraction_status'] not in ('ok','unique_valid')
        c['truncated']+=r['truncated'];c['tokens']+=r['generated_token_count'];c['detailed']+=r['detailed_diagnostic']
        row={k:r[k] for k in ['panel_index','identity','stratum','cell_key','extraction','end_reason','truncated','generated_token_count','detailed_diagnostic']}
        row.update(raw_record=str(path),attempt=str(attempt),target_gold_loaded=False)
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
report={'status':'3840_RAW_AND_BLIND_EXTRACTIONS_SEALED_AWAITING_PLANNING_AUDIT',
    'target_gold_loaded':False,'source_commit':'bf308cecf7551a66615523d5b446416d57549d9b',
    'records':len(records),'worker_count':len(workers),'cells':dict(cells),'runtime':versions,
    'cost':cost,'formal_allocated_gpu_hours':sum(c['allocated_gpu_hours'] for c in cost),
    'gpu_allocator_peak_bounds':gpu_peaks,'oom_count':0,
    'detailed_records':sum(r['detailed_diagnostic'] for r,_,_ in records),
    'detailed_loop_records':sum(r['detailed_diagnostic'] and r['cell_key']!='Native' for r,_,_ in records)}
(OUT/'sealed_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(OUT/'worker_evidence.json').write_text(json.dumps(workers,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['status','records','worker_count','formal_allocated_gpu_hours','oom_count','detailed_records','detailed_loop_records']},ensure_ascii=False))
