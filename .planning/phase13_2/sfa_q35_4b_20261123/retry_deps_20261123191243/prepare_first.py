from pathlib import Path
import sys,json,hashlib
from tokenizers import Tokenizer
p=Path(__file__).resolve().parent
repo=next(v for v in p.parents if (v/'src/tflt').exists())
sys.path[:0]=[str(p/'package'),str(repo/'src')]
from tflt.loopscope.phase13_2.evaluation_scoring import prepare_predictions
from entry import verify
from tflt.loopscope.phase13_2.evaluation_scoring import prepare_predictions
panel=list(map(json.loads,(p/'package/formal.jsonl').open()))
cfg=json.loads((p/'package/run.json').read_text());cell=cfg['cells'][0]; records={}
tokenizer=Tokenizer.from_file(str(repo.parent/'资产/数据/phase13_2/model_metadata/tokenizer.json'))
for f in (p/'readback_first').glob('**/records/*.json'):
 i=int(f.name[:6])
 if i>=len(panel):continue
 raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==f.stem[7:]
 x=json.loads(raw);verify(x,panel[i],dict(cell,benchmark=panel[i]['benchmark']),i)
 assert i not in records
 if x['benchmark']=='mmlu_pro' and len(x['generated_ids'])>2048:
  assert tokenizer.decode(x['generated_ids'],skip_special_tokens=False)==x['raw_generated_text']
  x['generated_text']=tokenizer.decode(x['generated_ids'][:2048],skip_special_tokens=False)
 records[i]=x
assert set(records)==set(range(2143))
a,b=prepare_predictions((records[i] for i in sorted(records)),panel,[dict(name=cell['group_id'])])
p=p/'first_scoring';p.mkdir(exist_ok=True)
for n,l in [('pending',a),('anonymous',b)]:
 (p/(n+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in l))
print(len(a),len(b))
