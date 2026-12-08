import json
from pathlib import Path
read=lambda p:list(map(json.loads,open(p)))
key=lambda x:(x['text'],str(x['options']),x['truncated'])
lookup={}
for p,a,s in [(Path('.'),'anon','sealed3'),(Path('.'),'anon4to7','sealed4to7'),(Path('../../sfa_q35_4b_20261123/resume_pack4_20261124100059'),'anon16','sealed16')]:
 d={x['review_id']:x for x in read(p/(s+'.jsonl')) if 'evidence' in x}
 for x in read(p/(a+'.jsonl')):
  if x['review_id'] in d:lookup[key(x)]=d[x['review_id']]
for h in ('w13_17','w15_19'):
 p=Path('../../gate_e')/h/'results_v1';d=json.loads((p/'review_decisions.json').read_text())
 for x in read(p/'anonymous_review.jsonl'):lookup[key(x)]=d[x['review_id']]
d={};groups={}
for x in read('anon8to15.jsonl'):
 if key(x) in lookup:d[x['review_id']]={k:lookup[key(x)][k] for k in ('prediction','evidence','reason')}
 else:groups.setdefault(key(x),[]).append(x)
Path('reuse8to15.json').write_text(json.dumps(d));Path('groups8to15.json').write_text(json.dumps(list(groups.values())))
for i,g in enumerate(groups.values()):print(i,g[0]['text'][-230:].replace('\n',' '))
