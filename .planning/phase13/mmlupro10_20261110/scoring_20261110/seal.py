import json,datetime,collections
from pathlib import Path
b=Path(__file__).parent;e=b/'extraction'
def read(n):return [json.loads(l) for l in (e/n).open()]
blind={x['review_id']:x for x in read('blind_review.jsonl')+read('blind_auto_supplement.jsonl')}
reviews=[]
for n in ['review_shard_0.jsonl','review_shard_1.jsonl','review_shard_2.jsonl','review_supplement_0.jsonl','review_supplement_1.jsonl']:reviews+=read(n)
r={x['review_id']:x for x in reviews};assert len(r)==len(reviews)==784 and set(r)==set(blind)
adjud=[]
for x in read('review_boundary_2.jsonl'):
 old=r[x['review_id']]
 if old['prediction']!=x['prediction']:
  adjud.append(dict(x,original_prediction=old['prediction'],adjudicator='root',adjudication='Independent boundary review accepted after direct terminal-context readback: completed explicit choice remains despite supporting caveats.'))
  r[x['review_id']]=adjud[-1]
# Fix explanatory wording of an already-null label/text conflict, preserving original.
x=next(x for x in read('blind_supplement_0.jsonl') if x['review_id'] in r and 'R' in x['review_id'] and x==read('blind_supplement_0.jsonl')[114])
for rid in x['equivalent_review_ids']:
 old=r[rid];a=dict(old,reason='Final D refers to the four-class feeding description of actual E; label/text conflict.',original_prediction=old['prediction'],adjudicator='root');adjud.append(a);r[rid]=a
for x in r.values():
 y=blind[x['review_id']];assert y['completion'][x['support_start']:x['support_end']]==x['support'];assert x['prediction'] is None or x['prediction'] in 'ABCDEFGHIJ'[:len(y['choices'])]
g=collections.defaultdict(list)
for rid,x in r.items():
 y=blind[rid];g[(tuple(y['choices']),y['completion'])].append(x['prediction'])
assert all(len(set(v))==1 for v in g.values())
with (e/'adjudication.jsonl').open('x') as f:
 for x in adjud:f.write(json.dumps(x,ensure_ascii=False)+'\n')
m={x['review_id']:x for x in read('review_mapping.private.jsonl')};initial=read('initial_predictions.jsonl');assert len(initial)==len(m)==21654
rows=[]
for x in initial:
 rid=x['review_id']; rv=r.get(rid); rows.append(dict(m[rid],prediction=rv['prediction'] if rv else x['prediction'],s2_predicted_label=x['s2']['predicted_label'],automatic_prediction=x['prediction'],truncated=x['truncated'],rule_version='explicit_final_choice_v1',review=rv or x['auto_candidate']))
assert len({(x['identity'],x['group_id']) for x in rows})==21654
with (b/'sealed_predictions.jsonl').open('x') as f:
 for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
manifest=dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),target_gold_loaded=False,rows=len(rows),N=1203,groups=18,reviewed=784,initial_review=344,supplement_review=440,initial_truncated_review=58,review_scope='terminal contexts plus selected expanded completions; not a full manual reading of all reasoning',adjudications=len(adjud),unresolved=sum(x['prediction'] is None for x in rows),direct_duplicate_consistency=True,rule='../资产/报告/phase13/明确最终选择与统计口径_v1.md')
(b/'prediction_seal.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(manifest)
