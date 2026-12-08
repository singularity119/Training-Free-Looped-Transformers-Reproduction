import json,re,datetime,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent;src=B.parent/'logiqa_bbh18_two_parsers_20261116'
rows=[json.loads(l) for l in (src/'predictions_sealed.jsonl').open()]
for x in rows:
 r=json.loads(Path(x['raw_path']).read_text());t=r['raw_completion'].rstrip();line=t.split('\n')[-1]
 assert line==x['last_line']
 if x['task']=='logiqa2':
  assert 'exactly one line in the form Answer: (X)' in r['prompt'];m=re.fullmatch(r'Answer: \(([A-Z])\)',line);p=m[1] if m else None
  q=line[9] if len(line)==11 and line.startswith('Answer: (') and line.endswith(')') else None
  rule='prompt_answer_line_choice_v1'
 else:
  literal=x['task']=='boolean_expressions';pat=r'(?:^| )answer is (True|False)\.$' if literal else r'(?:^| )answer is \(([A-Z])\)\.$'
  m=re.search(pat,t);p=m[1] if m else None
  candidates=[v for v in x['legal_labels'] if t=='answer is '+(v if literal else '('+v+')')+'.' or t.endswith(' answer is '+(v if literal else '('+v+')')+'.')];assert len(candidates)<=1;q=candidates[0] if candidates else None
  assert ('So the answer is True.' in r['prompt']) if literal else ('So the answer is (' in r['prompt'])
  rule='prompt_answer_is_literal_v1' if literal else 'prompt_answer_is_choice_v1'
 p=p if p in x['legal_labels'] else None;q=q if q in x['legal_labels'] else None;assert p==q
 x['exact']=p;x['literal']=p if x['task']=='boolean_expressions' else None;x['strict_rule']=rule
with (B/'predictions_with_literal_sealed.jsonl').open('x') as f:
 for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),gold_read=False,rows=len(rows),scope='9216 valid union; original8192',post_hoc=True,prior_aggregate_scores_seen=True,rule='User corrected to prompt-specific exact terminal answer format; no semantic fallback',sha256=hashlib.sha256((B/'predictions_with_literal_sealed.jsonl').read_bytes()).hexdigest())
(B/'seal.json').write_text(json.dumps(seal,indent=2));print(json.dumps(seal))
