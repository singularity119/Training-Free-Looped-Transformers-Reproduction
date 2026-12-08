from pathlib import Path
import sys,json,hashlib
p=Path(__file__).resolve().parent
repo=next(v for v in p.parents if (v/'src/tflt').exists())
sys.path[:0]=[str(p/'package'),str(repo/'src')]
from tflt.loopscope.phase13_2.evaluation_scoring import prepare_predictions
from entry import verify
panel=list(map(json.loads,(p/'package/formal.jsonl').open()))
cells=json.loads((p/'package/run.json').read_text())['cells'][:3];records={}
for f in (p/'readback').glob('**/records/*.json'):
 i=int(f.name[:6]);g,j=divmod(i,len(panel))
 if g>=3:continue
 raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==f.stem[7:]
 x=json.loads(raw);verify(x,panel[j],dict(cells[g],benchmark=panel[j]['benchmark']),i)
 if i in records:assert records[i]['generated_ids']==x['generated_ids'] and records[i]['input_ids']==x['input_ids']
 records[i]=x
from tflt.loopscope.phase13_2.evaluation_scoring import extract,answer_options
b=[]
for i,x in sorted(records.items()):
 row=panel[i%2143]
 if extract(x,row)['needs_review']:
  opts,domain=answer_options(row);b.append(dict(review_id=f'E{i:06d}',text=x['generated_text'],truncated=x['truncated'],options=opts,answer_domain=domain))
Path('anon.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in b))
