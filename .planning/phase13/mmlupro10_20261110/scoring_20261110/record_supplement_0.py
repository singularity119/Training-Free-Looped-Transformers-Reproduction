import json,sys
from pathlib import Path
b=Path(__file__).parent/'extraction';rows=[json.loads(l) for l in (b/'blind_supplement_0.jsonl').open()]
start=int(sys.argv[1]);labels=sys.argv[2].split()
with (b/'review_supplement_0.jsonl').open('a') as f:
 for i,label in enumerate(labels,start):
  r=rows[i];t=r['completion'];offset=max(0,len(t)-1300)
  for rid in r['equivalent_review_ids']:
   f.write(json.dumps(dict(review_id=rid,prediction=None if label=='U' else label,reason='Final commitment maps to the stated legal option despite preceding uncertainty.' if label!='U' else 'Final stated answer is N/A or no listed answer, attached to a letter whose actual option has different content; unresolved label/text mapping.',support=t[offset:],support_start=offset,support_end=len(t),review_scope='terminal_context',method='blind_review',reviewer='root_supplement'),ensure_ascii=False)+'\n')
print('recorded',start,len(labels))
