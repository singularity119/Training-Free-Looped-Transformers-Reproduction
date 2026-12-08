import json,re
from pathlib import Path
b=Path(__file__).parent;e=b/'extraction'
pred={r['review_id']:r for r in map(json.loads,(e/'initial_predictions.jsonl').open())}
mp=[r for r in map(json.loads,(e/'review_mapping.private.jsonl').open()) if pred[r['review_id']]['source']=='automatic_terminal']
flagged=[]
for m in mp:
 r=json.loads(Path(m['raw_path']).read_text());t=r['raw_completion']
 if re.search(r'N\s*/\s*A|none of (?:the|these|those) (?:options|answers|choices)|no (?:correct|valid) (?:option|answer|choice)',t[-2000:],re.I):
  flagged.append(dict(review_id=m['review_id'],choices=r['choices'],choice_labels=r['choice_labels'],completion=t,truncated=r['truncated']))
with (e/'blind_auto_supplement.jsonl').open('x') as f:
 for r in flagged:f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(json.dumps(dict(screened=len(mp),flagged=len(flagged),test_gold_loaded=False)))
