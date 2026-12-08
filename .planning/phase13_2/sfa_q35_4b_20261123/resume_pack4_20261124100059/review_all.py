import json
from pathlib import Path
read=lambda p:list(map(json.loads,open(p)))
key=lambda x:(x['text'],json.dumps(x['options'],sort_keys=True),x['truncated'])
lookup={}
for h in ['w15_19','w13_17']:
 p=Path('../../gate_e')/h/'results_v1';d=json.loads((p/'review_decisions.json').read_text())
 for x in read(p/'anonymous_review.jsonl'):lookup[key(x)]=d[x['review_id']]
d={x['review_id']:x for x in read('sealed6.jsonl')}
for x in read('anon.jsonl'):lookup[key(x)]={k:d[x['review_id']][k] for k in ('prediction','reason','evidence')}
dec={};groups={}
for x in read('anon16.jsonl'):
 if key(x) in lookup:dec[x['review_id']]=lookup[key(x)]
 else:groups.setdefault(key(x),[]).append(x)
Path('reuse16.json').write_text(json.dumps(dec));Path('unique16.json').write_text(json.dumps(list(groups.values())))
for i,g in enumerate(groups.values()):print(i,g[0]['text'][-240:].replace('\n',' '))
