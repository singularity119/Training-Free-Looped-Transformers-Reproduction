import json
from pathlib import Path
o=Path(__file__).resolve().parent;b=o/'prepared'
read=lambda p:[json.loads(l) for l in p.open()]
def key(x):return (x['text'],json.dumps(x['options'],sort_keys=True),x['truncated'])
old=o.parent/'scoring/prepared_20261119';dec={x['id']:x for x in read(old/'reviews.jsonl')};lookup={key(x):dec[x['id']] for x in read(old/'blind_review.jsonl')}
q=o.parent.parent/'logiqa_bbh18_20261110/verification';prior={}
for f in q.glob('review_choices*.json'):prior.update(json.loads(f.read_text()))
for x in json.loads((q/'review_unique.json').read_text()):lookup.setdefault(key(x),dict(prediction=prior[x['id']],evidence=x['text'][-950:]))
groups={};out=[]
for x in read(b/'blind_review.jsonl'):
 k=key(x)
 if k in lookup:
  y=lookup[k];assert y['evidence'] in x['text'];out.append(dict(id=x['id'],prediction=y['prediction'],evidence=y['evidence'],reason='全文、选项和截断状态与既有匿名复核相同'))
 else:groups.setdefault(k,[]).append(x)
(b/'reuse.json').write_text(json.dumps(out));(b/'unique.json').write_text(json.dumps(list(groups.values())));print(len(out),len(groups))
