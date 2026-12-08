import json,importlib.util,random,re
from pathlib import Path
R=Path('/Users/singularity/Desktop/tflt_digai');H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('diag',R/'tflt/.planning/phase13/format_diagnosis/20261103_followup/diagnose.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
rows=[json.loads(l) for l in (R/'tflt/.planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl').open()];scan={(x['identity'],x['cell_key']):x for x in json.loads((d.HERE/'scan.json').read_text())}
rows=[x for x in rows if x['stratum']!='gpqa_main'];random.Random(20261110).shuffle(rows)
private=[];review=[];accepted=[]
for n,x in enumerate(rows):
 raw=json.loads(Path(x['raw_record']).read_text());assert raw['identity']==x['identity'] and raw['cell_key']==x['cell_key']
 text=raw['raw_completion'];opts=scan[x['identity'],x['cell_key']]['options'];lit=x['stratum']=='boolean_expressions'
 cs=d.candidates(text,opts,lit);last=max((i+1 for i,l in enumerate(text.splitlines()) if l.strip()),default=0)
 vals={c['value'] for c in cs if c.get('value')};tail=[c for c in cs if c['line_number']==last and c.get('value')]
 safe=not x['truncated'] and len(vals)==1 and tail and all(c.get('value') for c in cs)
 rid=f'R{n:04d}';private.append(dict(id=rid,**x,options=opts))
 if safe:accepted.append(dict(id=rid,prediction=tail[-1]['value'],evidence=tail[-1]['line'],reason='Complete terminal answer, all detected explicit answers consistent; nontruncated',method='automatic_terminal'))
 else:review.append(dict(id=rid,options=opts,answer_domain=['True','False'] if lit else [o['label'] for o in opts],truncated=x['truncated'],text=text))
(H/'private.json').write_text(json.dumps(private,ensure_ascii=False));(H/'automatic.json').write_text(json.dumps(accepted,ensure_ascii=False));
for i in range(3):
 with (H/f'blind_{i}.jsonl').open('w') as f:
  for x in review[i::3]:f.write(json.dumps(x,ensure_ascii=False)+'\n')
print({'all':len(rows),'auto':len(accepted),'review':len(review),'truncated':sum(x['truncated'] for x in rows),'review_chars':sum(len(x['text']) for x in review)})
