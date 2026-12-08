import json,re,datetime,hashlib
from pathlib import Path
b=Path(__file__).resolve().parent
rows=[json.loads(l) for l in (b/'predictions_sealed.jsonl').open()]
for x in rows:
 line=x['last_line'];m=re.fullmatch(r"Final answer: (True|False)",line)
 p=m[1] if m else None
 assert p==({'Final answer: True':'True','Final answer: False':'False'}.get(line))
 x['literal']=p if not x['exact_applicable'] else None
with (b/'predictions_with_literal_sealed.jsonl').open('x') as f:
 for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
(b/'literal_seal.json').write_text(json.dumps(dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),gold_read=False,rows=len(rows),applicable=sum(not x['exact_applicable'] for x in rows),parsed=sum(x['literal'] is not None for x in rows),user_authorized=True,sha256=hashlib.sha256((b/'predictions_with_literal_sealed.jsonl').read_bytes()).hexdigest()),indent=2))
print((b/'literal_seal.json').read_text())
