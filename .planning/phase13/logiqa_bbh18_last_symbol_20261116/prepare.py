import json,re,datetime,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent;src=B.parent/'logiqa_bbh18_prompt_parsers_20261116'
rows=[json.loads(l) for l in (src/'predictions_with_literal_sealed.jsonl').open()]
for x in rows:
 r=json.loads(Path(x['raw_path']).read_text());t=r['raw_completion'];legal=x['legal_labels'];literal=x['task']=='boolean_expressions'
 pattern=r'\b(?:True|False)\b' if literal else r'\b['+''.join(legal)+r']\b'
 matches=list(re.finditer(pattern,t));m=matches[-1] if matches else None;p=m[0] if m else None
 # Independent tokenization verifies the last eligible standalone symbol.
 tokens=re.findall(r'\w+',t);eligible=[v for v in tokens if v in legal];q=eligible[-1] if eligible else None;assert p==q
 x['exact']=p;x['literal']=p if literal else None;x['strict_rule']='last_standalone_literal_v1' if literal else 'last_standalone_legal_choice_v1';x['match_start']=m.start() if m else None;x['match_end']=m.end() if m else None;x['match_context']=t[max(0,m.start()-150):m.end()+200] if m else None;x['symbol_matches']=len(matches)
with (B/'predictions_with_literal_sealed.jsonl').open('x') as f:
 for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),gold_read=False,rows=len(rows),post_hoc=True,prior_scores_seen=True,rule='last standalone legal option label or case-sensitive True/False in entire raw completion; no commitment or contradiction checks',independent_tokenization_check=True,sha256=hashlib.sha256((B/'predictions_with_literal_sealed.jsonl').read_bytes()).hexdigest())
(B/'seal.json').write_text(json.dumps(seal,indent=2));print(json.dumps(seal))
