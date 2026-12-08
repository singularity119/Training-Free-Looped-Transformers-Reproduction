import csv,json,re,hashlib
from collections import Counter,defaultdict
from pathlib import Path
from tokenizers import Tokenizer
out=Path(__file__).resolve().parent
repo=next(x for x in out.parents if (x/'src/tflt').exists())
old=repo/'.planning/phase13_2/gate_e/w13_17'
tok=Tokenizer.from_file(str(repo.parent/'资产/数据/phase13_2/model_metadata/tokenizer.json'))
gold=json.loads((old/'results_v1/gold_mapping.json').read_text())
panel=[json.loads(l) for l in (out.parent/'package/formal.jsonl').open()]
data=defaultdict(dict); prompts={};result=[]
for root,new in [(out.parent/'readback_first',True),(old/'attempt01/readback',False)]:
 for p in root.glob('**/records/*.json'):
  idx=int(p.name[:6]); row=panel[idx%2143]
  if row['benchmark']!='mmlu_pro' or new and idx>=2143:continue
  x=json.loads(p.read_text());i=x['identity'];k=x['config_name'];assert i==row['identity']
  h=hashlib.sha256(str(x['input_ids']).encode()).digest()
  assert prompts.setdefault(i,h)==h
  ids=x['generated_ids'];full=x['generated_text'];prefix=full if len(ids)<=2048 else tok.decode(ids[:2048],skip_special_tokens=False)
  labels=row['choice_labels']
  def score(t):
   m=re.fullmatch(r'Final answer: \(([A-Z])\)',t.rstrip().split('\n')[-1])
   return 'U' if not m or m[1] not in labels else 'C' if m[1]==gold[i] else 'W'
  v=(score(prefix),score(full),len(ids)>2048)
  assert data[k].setdefault(i,v)==v
sfa=next(k for k in data if k.startswith('sfa'))
for k,rs in data.items():
 assert len(rs)==1203
 c=Counter(v[0] for v in rs.values());f=Counter(v[1] for v in rs.values())
 gains=sum(rs[i][0]!='C' and data[sfa][i][0]=='C' for i in rs);loss=sum(rs[i][0]=='C' and data[sfa][i][0]!='C' for i in rs)
 result.append(dict(config=k,C2048=c['C'],W2048=c['W'],U2048=c['U'],C8192=f['C'],W8192=f['W'],U8192=f['U'],over2048=sum(v[2] for v in rs.values()),gain=gains,loss=loss))
print(sorted(result,key=lambda r:-r['C2048']))
with (out/'mmlu_budget_comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
