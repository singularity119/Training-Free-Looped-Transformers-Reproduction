from pathlib import Path
import sys,json,hashlib
p=Path(__file__).resolve().parent
repo=next(v for v in p.parents if (v/'src/tflt').exists())
sys.path[:0]=[str(p/'package'),str(repo/'src')]
from tflt.loopscope.phase13_2.evaluation_scoring import prepare_predictions
from entry import verify
panel=list(map(json.loads,(p/'package/formal.jsonl').open()))
cells=json.loads((p/'package/run.json').read_text())['cells'][:15];records={}
for f in (p/'readback').glob('**/records/*.json'):
 i=int(f.name[:6]);g,j=divmod(i,len(panel))
 if not 7<=g<15:continue
 raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==f.stem[7:]
 x=json.loads(raw);verify(x,panel[j],dict(cells[g],benchmark=panel[j]['benchmark']),i)
 if i in records:assert records[i]['generated_ids']==x['generated_ids'] and records[i]['input_ids']==x['input_ids']
 records[i]=x
assert len(records)==17144
a,b=prepare_predictions((records[i] for i in sorted(records)),panel,[dict(name=c['group_id']) for c in cells[7:]])
for name,rows in [('pending',a),('anon',b)]:Path(name+'8to15.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
