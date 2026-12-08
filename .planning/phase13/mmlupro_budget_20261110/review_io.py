import json,sys
from pathlib import Path
b=Path(__file__).parent;r=[json.loads(l) for l in (b/'unique_blind.jsonl').open()]
if sys.argv[1]=='show':
 for i in range(int(sys.argv[2]),min(int(sys.argv[3]),len(r))):
  x=r[i];print('\nINDEX',i,'\n',x['completion'][-550:])
elif sys.argv[1]=='detail':
 for i in map(int,sys.argv[2:]):
  x=r[i];print('\nINDEX',i,'CHOICES',x['choices']);print(x['completion'][-2200:])
elif sys.argv[1]=='record':
 start=int(sys.argv[2]);labels=sys.argv[3].split()
 with (b/'reviews.jsonl').open('a') as f:
  for i,label in enumerate(labels,start):
   x=r[i];t=x['completion'];s=max(0,len(t)-550)
   f.write(json.dumps(dict(review_id=x['review_id'],prediction=None if label=='U' else label,reason='No completed unrevoked final commitment in visible cutoff; ongoing or reopened reasoning' if label=='U' else 'Completed explicit choice remains at cutoff',support=t[s:],support_start=s,support_end=len(t),scope='terminal_context_screen_with_selected_expansions',reviewer='root'),ensure_ascii=False)+'\n')
 print('recorded',start,len(labels))
