import json,collections,hashlib,datetime
from pathlib import Path
b=Path(__file__).parent;e=b.parent/'mmlupro10_20261110/scoring_20261110/extraction'
def read(p):return [json.loads(l) for l in p.open()]
def write(p,rs):
 with p.open('x') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
labels={'Q00308':'H','Q12398':'E','Q14220':'H','Q15449':'F'}
new=[]
for x in read(b/'unique_pending.jsonl'):
 t=x['completion'];start=max(0,len(t)-1800)
 for rid in x['equivalent_review_ids']:new.append(dict(review_id=rid,prediction=labels[x['review_id']],support=t[start:],support_start=start,support_end=len(t),reason='Completed terminal explicit commitment; no withdrawal or attached conflicting option text. Formatting does not change the commitment.',method='new_anonymous_semantic_review',review_scope='Actual choices and terminal 1800 characters, full text accessed where needed; no question solving or gold.'))
write(b/'new_reviews.jsonl',new);nr={x['review_id']:x for x in new}
blind={x['review_id']:x for n in ['blind_review.jsonl','blind_auto_supplement.jsonl'] for x in read(e/n)};rv={}
for n in ['review_shard_0.jsonl','review_shard_1.jsonl','review_shard_2.jsonl','review_supplement_0.jsonl','review_supplement_1.jsonl','adjudication.jsonl']:
 for x in read(e/n):rv[x['review_id']]={**x,'evidence_file':str(e/n)}
cache={}
for rid,x in rv.items():
 y=blind[rid];assert y['completion'][x['support_start']:x['support_end']]==x['support'];key=(tuple(y['choices']),y['completion'],y['truncated'])
 if key in cache:assert cache[key]['prediction']==x['prediction']
 cache[key]=x
p=read(b/'initial_predictions.jsonl');reuse=[];check={}
for x in p:
 r=json.loads(Path(x['raw_path']).read_text());t=r['raw_completion'];key=(tuple(r['choices']),t,r['truncated']);h=cache.get(key)
 if h:
  reuse.append(dict(review_id=x['review_id'],historical_review_id=h['review_id'],evidence_file=h['evidence_file'],exact_text_options_truncation=True,initial_A=x['A'],review_A=h['prediction']))
  x.update(A=h['prediction'],A_source='historical_semantic_review',A_evidence=h)
 elif x['A_source']=='pending':
  y=nr[x['review_id']];assert t[y['support_start']:y['support_end']]==y['support'];x.update(A=y['prediction'],A_source='new_semantic_review',A_evidence=y)
 assert x['A_source']!='pending'
 for k in ['A','B']:assert x[k] is None or x[k] in r['choice_labels']
 if key in check:assert check[key]==x['A']
 check[key]=x['A']
write(b/'all_reuse_audit.jsonl',reuse);write(b/'sealed_predictions.jsonl',p)
a=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=len(p),gold_read=False,post_hoc=True,A_sources=collections.Counter(x['A_source'] for x in p),new_review_rows=len(new),new_review_unique=4,reused_rows=len(reuse),reused_unique=len({x['historical_review_id'] for x in reuse}),semantic_override_of_initial_auto=sum(x['initial_A']!=x['review_A'] for x in reuse),exact_duplicate_consistency=True,sha256=hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest())
(b/'prediction_seal.json').write_text(json.dumps(a,indent=2)+'\n');print(json.dumps(a,indent=2))
