import importlib.util,json,datetime,collections
from pathlib import Path
from tflt.loopscope.phase13_runner import load_panel,ARMS
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('coverage13','scripts/loopscope/phase13_coverage.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
panel=load_panel(ROOT/'panel.jsonl','gpqa_full448');by={p['panel_index']:p for p in panel}
oldpanel=load_panel(ROOT.parents[1]/'gate_c/packing4_20261102T111103Z/panel.jsonl');oldby={p['panel_index']:p for p in oldpanel}
pool=json.loads(Path('../资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json').read_text());inputs={r['identity']:r['input_ids'] for r in pool['rows']}
oldenv=json.loads((ROOT/'compatibility.json').read_text())['old_runtime']
refs=json.loads((ROOT/'reuse_mapping.json').read_text());entries=[];seen=set();counts=collections.Counter();fails=collections.Counter();workers=set()
for item in refs:entries.append((Path(item['raw_record']),item['panel_index'],'reused_original',oldby))
for attempt,roots in [('formal_r1',[ROOT/'formal_r1/readback/node-0/runs',ROOT/'formal_r1/readback/node-1/runs']),('repair8_r3',[ROOT/'repair8_r3/readback/runs'])]:
 for root in roots:
  for path in sorted(root.glob('*/records/*.jsonl')):entries.append((path,None,attempt,by))
assert len(entries)==2688,len(entries)
out=ROOT/'final_verification';out.mkdir()
records=[]
for path,index,origin,metadata in entries:
 r=json.loads(path.read_text());_,failed=c.validate_record(r,metadata)
 index=r['panel_index'] if index is None else index
 assert by[index]['identity']==r['identity'];assert r['input_token_ids']==inputs[r['identity']]
 key=(r['identity'],r['cell_key']);assert key not in seen;seen.add(key)
 w=path.parent.parent
 if w not in workers:
  env=json.loads((w/'env.json').read_text());assert {k:env[k] for k in oldenv}==oldenv;workers.add(w)
 counts[origin]+=1;fails[r['cell_key']]+=int(failed)
 records.append(dict(panel_index=index,original_panel_index=r['panel_index'],identity=r['identity'],cell_key=r['cell_key'],raw_record=str(path.resolve()),origin=origin,extraction=r['extraction'],generated_token_count=r['generated_token_count'],truncated=r['truncated'],detailed_diagnostic=r['detailed_diagnostic'],target_gold_loaded=False))
assert seen=={(p['identity'],a) for p in panel for a in ARMS}
for arm in ARMS:assert sum(x['cell_key']==arm for x in records)==448
cost=[]
for attempt,cards in [('formal_r1',16),('repair8_r3',8)]:
 s=json.loads((ROOT/attempt/'monitor/latest.json').read_text());start=datetime.datetime.fromisoformat(s['trainingStartTime']);end=datetime.datetime.fromisoformat(s['trainingEndTime']);seconds=(end-start).total_seconds();cost.append(dict(attempt=attempt,job_id=s['job_id'],status=s['platform_status'],allocated_gpus=cards,seconds=seconds,gpu_hours=seconds*cards/3600))
summary=dict(status='GPQA_FULL_RAW_AND_FROZEN_BLIND_EXTRACTIONS_SEALED',expected_pairs=2688,valid_pairs=2688,missing_pairs=0,invalid_records=0,counts=dict(counts),per_arm=448,parse_failures_by_arm=dict(fails),extracted_pairs=2688-sum(fails.values()),detailed_records=sum(x['detailed_diagnostic'] for x in records),runtime=oldenv,cost=cost,new_generation_gpu_hours=sum(x['gpu_hours'] for x in cost),gold_accessed=False,scoring_performed=False,scope='development_extension_not_independent_validation')
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
with (out/'blind_extractions.jsonl').open('x') as f:
 for x in sorted(records,key=lambda x:(x['panel_index'],x['cell_key'])):f.write(json.dumps(x,ensure_ascii=False)+'\n')
print(json.dumps(summary,ensure_ascii=False))
