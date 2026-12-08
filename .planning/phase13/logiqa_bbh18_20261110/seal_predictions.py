"""Seal v1 predictions without loading targets or prior scores."""
import json,datetime
from pathlib import Path
B=Path(__file__).resolve().parent;V=B/'verification'
O=B.parents[3]/'资产/报告/phase13/logiqa_bbh18_20261110';O.mkdir(parents=True,exist_ok=True)
choices={}
for f in sorted(V.glob('review_choices*.json')):
 d=json.loads(f.read_text());assert not set(d)&set(choices);choices.update(d)
unique={x['id']:x for x in json.loads((V/'review_unique.json').read_text())}
assert set(choices)==set(unique)
aliases=json.loads((V/'review_aliases.json').read_text())
dec={x['id']:x for x in json.loads((V/'automatic.json').read_text())}
supplement=json.loads((V/'supplement_decisions.json').read_text())
assert set(supplement)=={x['id'] for x in json.loads((V/'supplement_flags.json').read_text())}
for rid,pred in supplement.items():
 assert dec[rid]['prediction']==pred
 dec[rid]['supplement_review']='Terminal contextual conflict check confirmed final commitment'
for rid,representative in aliases.items():
 x=unique[representative];prediction=choices[representative]
 assert prediction is None or prediction in x['answer_domain']
 dec[rid]=dict(id=rid,prediction=prediction,evidence=x['text'][-950:],method='anonymous_semantic_review',representative=representative,reason='Terminal commitment retained after reconsideration' if prediction else 'Commitment withdrawn or unresolved reconsideration at end')
p=json.loads((V/'private.json').read_text());assert len(p)==len(dec)==9216
rows=[x|dec[x['id']] for x in p]
# Whole-text equality check uses readable direct content, never digests.
same={}
for x in rows:
 raw=json.loads(Path(x['raw_path']).read_text());key=(x['source_index'],raw['raw_completion'])
 if key in same:assert same[key]==x['prediction'],x['id']
 same[key]=x['prediction']
with (O/'predictions_sealed.jsonl').open('x') as f:
 for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=9216,automatic=9030,semantic_review=186,unique_review_texts=147,truncated=sum(x['truncated'] for x in rows),unresolved=sum(x['prediction'] is None for x in rows),gold_read=False,duplicate_text_consistent=True,review_scope='Whole-text programmatic screening, anonymous terminal-context semantic review with expanded context where needed; not word-by-word manual reading of all outputs')
(V/'seal.json').write_text(json.dumps(seal,indent=2));print(json.dumps(seal));print(O)
