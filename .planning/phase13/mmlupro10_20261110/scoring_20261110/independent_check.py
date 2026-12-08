import json,csv,collections,datetime
from pathlib import Path
b=Path(__file__).parent;out=Path('/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/mmlupro10_20261110')
rows=[json.loads(l) for l in (b/'sealed_predictions.jsonl').open()];gold={x['identity']:x['answer_index'] for l in (b/'gold_join.jsonl').open() if (x:=json.loads(l))};panel={x['identity']:x for l in (b.parent/'panel_20261110/panel.jsonl').open() if (x:=json.loads(l))}
checks=0
for view,field in [('main','prediction'),('s2','s2_predicted_label'),('automatic','automatic_prediction')]:
 values={(x['group_id'],x['identity']):('U' if x[field] is None else 'C' if ord(x[field])-65==gold[x['identity']] else 'W') for x in rows}
 tables=[]
 for name in ['overall','domains']:
  for r in csv.DictReader((out/f'{view}_{name}.csv').open(encoding='utf-8-sig')):
   ids=[i for i,p in panel.items() if r['scope']=='overall' or p['category']==r['scope']];v=[values[r['group_id'],i] for i in ids];c=collections.Counter(v)
   assert len(ids)==int(r['N']) and all(c[k]==int(r[k]) for k in 'CWU');assert abs(c['C']/len(ids)-float(r['ACC']))<1e-12
   for prefix,ref in [('Native','Native'),('same_k',r['same_k_reference'])]:
    if not ref:continue
    gain=sum(values[r['group_id'],i]=='C' and values[ref,i]!='C' for i in ids);loss=sum(values[r['group_id'],i]!='C' and values[ref,i]=='C' for i in ids)
    assert gain==int(r[prefix+'_gain']) and loss==int(r[prefix+'_loss']);assert abs(float(r[prefix+'_delta_pp'])-100*(gain-loss)/len(ids))<1e-10
   tables.append(r);checks+=1
 for r in csv.DictReader((out/f'{view}_macro.csv').open(encoding='utf-8-sig')):
  ds=[x for x in tables if x['scope']!='overall' and x['group_id']==r['group_id']];assert len(ds)==14;assert abs(float(r['macro_ACC'])-sum(float(x['ACC']) for x in ds)/14)<1e-12;checks+=1
result=dict(status='COUNTS_AND_PAIRED_RECOMPUTATION_MATCH',checked_summary_rows=checks,sealed_rows=len(rows),timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),implementation='standalone direct sealed label versus gold index; no scoring module import')
(out/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
