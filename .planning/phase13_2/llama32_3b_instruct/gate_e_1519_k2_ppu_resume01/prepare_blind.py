from pathlib import Path
import sys,json,re,hashlib,collections
repo=Path('tflt').resolve();sys.path.insert(0,str(repo/'src'))
from tflt.loopscope.phase13_2.evaluation_scoring import extract,answer_options
d=repo/'.planning/phase13_2/llama32_3b_instruct/gate_e_1519_k2_ppu_resume01';out=d/'analysis';out.mkdir(exist_ok=True)
panel=list(map(json.loads,(d/'package/formal.jsonl').open()));cfg=json.load((d/'package/config.json').open())
objs={m[2]:m[1] for ln in (d/'result_objects.txt').read_text().splitlines() if (m:=re.search(r' ([0-9A-F]{32}) +oss://.*?/groups/([^ ]+/\d{4}\.json)$',ln))}
rows=[];reviews={};miss=[];native={};eq=collections.Counter()
for ci,c in enumerate(cfg['cells']):
 g=c['group_id'];gp=d/'readback'/g
 assert json.load((gp/'_SUCCESS.json').open())['rows']==2143
 for i,p in enumerate(panel):
  key=f'{g}/{i:04d}.json'
  if key not in objs:
   miss.append((g,i,p['benchmark'],p['identity']));continue
  raw=(d/'readback'/key).read_bytes();assert hashlib.md5(raw).hexdigest().upper()==objs[key],key
  r=json.loads(raw);ids=r['generated_ids']
  assert (r['config'],r['window'],r['pair_index'],r['identity'],r['benchmark'],r['task'],r['max_new_tokens'],r['target_gold_loaded'],r['model_dir'])==(c,[15,19],ci*2143+i,p['identity'],p['benchmark'],p['task'],8192,False,cfg['model_dir'])
  assert ids and len(ids)==r['generated_token_count'] and r['truncated']==(ids[-1] not in r['eos_token_ids']) and (not r['truncated'] or len(ids)==8192)
  h=hashlib.sha256(str(ids).encode()).hexdigest()
  if g=='Native':native[i]=h
  elif g=='Loop_K1':eq[h==native[i]]+=1
  z=extract(r,p);row=dict(config=g,i=i,identity=p['identity'],bench=p['benchmark'],method=z['method'],prediction=z['prediction'],truncated=r['truncated'])
  if z['needs_review']:
   opt,domain=answer_options(p);review=dict(text=r['generated_text'],options=opt,domain=domain,truncated=r['truncated'])
   sig=hashlib.sha256(json.dumps(review,sort_keys=True).encode()).hexdigest();reviews[sig]=review;row['review']=sig
  rows.append(row)
assert len(rows)==2143 and not miss
(out/'pending.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(out/'anonymous.json').write_text(json.dumps(reviews));(out/'coverage.json').write_text(json.dumps(dict(missing=miss,verified=len(rows),native_k1_equal=eq[True]),indent=2))
print(len(rows),len(reviews),eq)
