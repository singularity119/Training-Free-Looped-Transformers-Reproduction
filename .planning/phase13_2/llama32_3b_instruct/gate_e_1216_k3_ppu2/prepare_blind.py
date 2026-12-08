from pathlib import Path
import sys,json,re,collections
repo=Path('tflt').resolve();sys.path.insert(0,str(repo/'src'))
from tflt.loopscope.phase13_2.evaluation_scoring import extract,answer_options
d=repo/'.planning/phase13_2/llama32_3b_instruct/gate_e_1216_k3_ppu2';out=d/'analysis';out.mkdir(exist_ok=True)
panel=list(map(json.loads,(d/'package/formal.jsonl').open()));cfg=json.load((d/'package/config.json').open())
rows=[];reviews={};review_ids={};miss=[]
for ci,c in enumerate(cfg['cells']):
 g=c['group_id'];gp=d/'readback'/g
 assert json.load((gp/'_SUCCESS.json').open())['rows']==2143
 for i,p in enumerate(panel):
  key=f'{g}/{i:04d}.json'
  if not (d/'readback'/key).is_file():
   miss.append((g,i,p['benchmark'],p['identity']));continue
  raw=(d/'readback'/key).read_bytes()
  r=json.loads(raw);ids=r['generated_ids']
  assert (r['config'],r['window'],r['pair_index'],r['identity'],r['benchmark'],r['task'],r['max_new_tokens'],r['target_gold_loaded'],r['model_dir'])==(c,[12,16],ci*2143+i,p['identity'],p['benchmark'],p['task'],8192,False,cfg['model_dir'])
  assert ids and len(ids)==r['generated_token_count'] and r['truncated']==(ids[-1] not in r['eos_token_ids']) and (not r['truncated'] or len(ids)==8192)
  z=extract(r,p);row=dict(config=g,i=i,identity=p['identity'],bench=p['benchmark'],method=z['method'],prediction=z['prediction'],truncated=r['truncated'])
  if z['needs_review']:
   opt,domain=answer_options(p);review=dict(text=r['generated_text'],options=opt,domain=domain,truncated=r['truncated'])
   sig=review_ids.setdefault(json.dumps(review,sort_keys=True),f'R{len(review_ids):04d}');reviews[sig]=review;row['review']=sig
  rows.append(row)
assert len(rows)==2143 and not miss
(out/'pending.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(out/'anonymous.json').write_text(json.dumps(reviews));(out/'coverage.json').write_text(json.dumps(dict(missing=miss,verified=len(rows),window=cfg["window"]),indent=2))
print(len(rows),len(reviews))
