"""Gold-free final-choice v1 screening; no prior predictions loaded."""
import json,random,importlib.util,re
from pathlib import Path
B=Path(__file__).resolve().parent;V=B/'verification'
spec=importlib.util.spec_from_file_location('diag',B.parent/'format_diagnosis/20261103_followup/diagnose.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
items=json.loads((V/'raw_mapping.json').read_text());random.Random(20261116).shuffle(items)
panel={r['source_index']:r for r in map(json.loads,(B/'formal1_20261110150825/package/panel.jsonl').open())}
private=[];auto=[];review=[]
for n,item in enumerate(items):
 r=json.loads(Path(item['raw_path']).read_text());text=r['raw_completion'];opts=r['answer_spec'].get('options',[]);lit=r['task']=='boolean_expressions'
 if r['task']=='logiqa2':opts=[dict(label=a,text=b) for a,b in zip('ABCD',panel[r['source_index']]['options'])]
 cs=d.candidates(text,opts,lit);last=max((i+1 for i,l in enumerate(text.splitlines()) if l.strip()),default=0)
 vals={c['value'] for c in cs if c.get('value')};tail=[c for c in cs if c['line_number']==last and c.get('value')]
 safe=not r['truncated'] and len(vals)==1 and tail and all(c.get('value') for c in cs)
 rid=f'J{n:04d}'
 private.append(dict(id=rid,**item,identity=r['identity'],task=r['task'],benchmark=r['benchmark'],truncated=r['truncated']))
 if safe:auto.append(dict(id=rid,prediction=tail[-1]['value'],evidence=tail[-1]['line'],reason='Nontruncated terminal commitment; all detected explicit answers consistent',method='automatic_terminal'))
 else:review.append(dict(id=rid,options=opts,answer_domain=['True','False'] if lit else [o['label'] for o in opts],truncated=r['truncated'],text=text))
(V/'private.json').write_text(json.dumps(private,ensure_ascii=False))
(V/'automatic.json').write_text(json.dumps(auto,ensure_ascii=False))
with (V/'blind_review.jsonl').open('w') as f:
 for x in review:f.write(json.dumps(x,ensure_ascii=False)+'\n')
print(dict(total=len(items),automatic=len(auto),review=len(review),review_characters=sum(len(x['text']) for x in review)))
