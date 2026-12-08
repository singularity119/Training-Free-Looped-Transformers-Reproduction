import json,random,collections,hashlib,datetime
from pathlib import Path
from parsers import auto,strict
b=Path(__file__).parent;o=b.parent/'mmlupro10_20261110/scoring_20261110';e=o/'extraction'
def read(p):return [json.loads(l) for l in p.open()]
def write(p,rs):
 with p.open('x') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
blind={x['review_id']:x for n in ['blind_review.jsonl','blind_auto_supplement.jsonl'] for x in read(e/n)}
reviews={}
for n in ['review_shard_0.jsonl','review_shard_1.jsonl','review_shard_2.jsonl','review_supplement_0.jsonl','review_supplement_1.jsonl','adjudication.jsonl']:
 for r in read(e/n):reviews[r['review_id']]={**r,'evidence_file':str(e/n)}
cache={}
for rid,r in reviews.items():
 x=blind[rid];assert x['completion'][r['support_start']:r['support_end']]==r['support']
 key=(tuple(x['choices']),x['completion'],x['truncated'])
 if key in cache:assert cache[key]['prediction']==r['prediction']
 cache[key]=r
m=json.loads((o/'combined_mapping.json').read_text());random.Random(20261116).shuffle(m)
seen=set();identities={};groups=collections.Counter();source=collections.Counter();p=[];pending=[];reuse=[]
for i,x in enumerate(m):
 r=json.loads(Path(x['raw_path']).read_text());assert r['identity']==x['identity'] and r['group_id']==x['group_id']
 key=(r['group_id'],r['identity']);assert key not in seen;seen.add(key);groups[r['group_id']]+=1
 c=r['choices'];assert r['choice_labels']==list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(c)]) and r['target_gold_loaded'] is False
 if r['identity'] in identities:assert identities[r['identity']]==c
 identities[r['identity']]=c
 source['preflight' if '/preflight1_' in x['raw_path'] else 'formal']+=1
 t=r['raw_completion'];a=auto(t,c,r['truncated']);rid=f'Q{i:05d}';hist=cache.get((tuple(c),t,r['truncated']))
 z=dict(review_id=rid,**x,A=a['predicted_letter'] if a else None,B=strict(t,c),A_source='gpqa_automatic' if a else 'pending',truncated=r['truncated'],category=r['category'],choices=c)
 if a:z['A_evidence']=a
 else:
  if hist:
   z.update(A=hist['prediction'],A_source='historical_semantic_review',A_evidence=hist);reuse.append(dict(review_id=rid,historical_review_id=hist['review_id'],evidence_file=hist['evidence_file'],exact_text_options_truncation=True))
  else:pending.append(dict(review_id=rid,choices=c,completion=t,truncated=r['truncated']))
 p.append(z)
assert len(seen)==21654 and len(identities)==1203 and len(groups)==18 and set(groups.values())=={1203}
write(b/'source_index.jsonl',m);write(b/'initial_predictions.jsonl',p);write(b/'blind_pending.jsonl',pending);write(b/'reuse_audit.jsonl',reuse)
g={}
for x in pending:g.setdefault((tuple(x['choices']),x['completion'],x['truncated']),[]).append(x['review_id'])
u=[dict(review_id=rs[0],equivalent_review_ids=rs,choices=list(k[0]),completion=k[1],truncated=k[2]) for k,rs in g.items()];write(b/'unique_pending.jsonl',u)
audit=dict(rows=len(seen),identities=len(identities),groups=groups,source=source,A_sources=collections.Counter(x['A_source'] for x in p),pending_unique=len(u),gold_read=False,prior_automatic_labels_read=False,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rules_code_sha256={n:hashlib.sha256((b/n).read_bytes()).hexdigest() for n in ['RULES.md','parsers.py','gpqa_extract.original.py']})
(b/'preparation.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
