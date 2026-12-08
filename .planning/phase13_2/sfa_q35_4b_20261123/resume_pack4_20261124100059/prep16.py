from pathlib import Path
import sys,json,hashlib
p=Path(__file__).resolve().parent
repo=next(v for v in p.parents if (v/'src/tflt').exists())
sys.path[:0]=[str(p/'package'),str(repo/'src')]
from tflt.loopscope.phase13_2.evaluation_scoring import prepare_predictions
from entry import verify
panel=list(map(json.loads,(p/'package/formal.jsonl').open()))
cells=json.loads((p/'package/run.json').read_text())['cells'];records={};hashes={}
for f in (p/'readback').glob('**/records/*.json'):
 i=int(f.name[:6]);g,j=divmod(i,len(panel))
 assert g<16
 raw=f.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=f.stem[7:]:
  assert str(i) in json.loads(Path('completion-coverage.json').read_text())['duplicate_readback'];continue
 x=json.loads(raw);verify(x,panel[j],dict(cells[g],benchmark=panel[j]['benchmark']),i)
 if i in records:assert hashes[i]==f.stem[7:]
 hashes[i]=f.stem[7:]
 records[i]={k:x[k] for k in ('identity','config_name','generated_text','truncated')}
assert len(records)==34288
a,b=prepare_predictions((records[i] for i in sorted(records)),panel,[dict(name=c['group_id']) for c in cells])
for name,rows in [('pending',a),('anon',b)]:Path(name+'16.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
