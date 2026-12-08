import concurrent.futures,collections,datetime,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'src'))
from tflt.loopscope.phase12_pipeline import selected_cells,BENCHMARKS,COUNTS,CELLS
BASE='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/'
FLAGS=['--quiet','--endpoint','oss-cn-zhangjiakou.aliyuncs.com','--retry-times','0','--connect-timeout','5','--read-timeout','60']
OUT=Path('.planning/phase12/gate_c_recovery_c1_20261027_r1');OUT.mkdir(exist_ok=False)
def read_lines(uri):
 p=subprocess.Popen(['/Users/singularity/.local/bin/ossutil','cat',uri,*FLAGS],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 for line in p.stdout:
  if line.strip():yield line
 err=p.stderr.read();code=p.wait()
 if code:raise RuntimeError(f'OSS read failed {code} for {uri}: '+err.decode()[-200:])
inputs=[]
for b in BENCHMARKS:
 rows=[json.loads(line) for line in read_lines(BASE+'data/gate_a_20261026T0910Z/inference/'+b+'.jsonl')]
 assert len(rows)==COUNTS[b]
 assert all(not {'target','gold','correct','score','solution'}.intersection(r) for r in rows)
 inputs.extend(rows)
cells=selected_cells()
def recover(rank):
 seen=set();stats=collections.defaultdict(lambda:{'n':0,'max_generated':0,'length8192_n':0,'peak_reserved_bytes':0,'peak_allocated_bytes':0,'elapsed_seconds_sum':0,'generated_tokens':0,'extraction':collections.Counter()})
 invalid=0;partial=0;full=0
 uri=BASE+'gate_c/c1_20261026T154500Z/runs/worker-%02d/records.jsonl'%rank
 for line in read_lines(uri):
  if not line.endswith(b'\n'):partial+=1;continue
  r=json.loads(line);full+=1
  if r.get('status')!='OK':invalid+=1;continue
  i=r['canonical_index'];c=r['cell_key'];pair=(i,c)
  assert 0<=i<len(inputs) and c in cells and r['identity']==inputs[i]['identity']
  assert pair not in seen and r['rank']==rank and r['world_size']==16 and (i*5+CELLS.index(c))%16==rank
  assert r['cell']==cells[c] and r['seed']==20261026+i and r['target_gold_loaded'] is False
  assert isinstance(r['raw_completion'],str) and isinstance(r['extraction'],dict)
  assert isinstance(r['generated_token_ids'],list) and len(r['generated_token_ids'])==r['generated_token_count']
  assert r['generated_token_count']<=8192 and r['input_token_ids'] and r['prompt_token_length']==len(r['input_token_ids'])
  seen.add(pair);s=stats[(r['benchmark'],c)];s['n']+=1;s['max_generated']=max(s['max_generated'],r['generated_token_count']);s['length8192_n']+=r['generated_token_count']==8192
  for field in ['peak_reserved_bytes','peak_allocated_bytes']:s[field]=max(s[field],r[field])
  s['elapsed_seconds_sum']+=r['elapsed_seconds'];s['generated_tokens']+=r['generated_token_count'];s['extraction'][r['extraction']['extraction_status']]+=1
 return {'rank':rank,'pairs':sorted(seen),'full_lines':full,'invalid':invalid,'partial_tails':partial,'stats':[dict(benchmark=b,cell_key=c,**s) for (b,c),s in stats.items()]}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(recover,range(16)))
allpairs=[tuple(p) for r in results for p in r['pairs']];assert len(allpairs)==len(set(allpairs))
seen=set(allpairs);missing=[{'canonical_index':i,'cell_key':c} for i in range(len(inputs)) for c in CELLS if (i,c) not in seen]
assert len(seen)+len(missing)==42915
summary={'recovered':len(seen),'missing':len(missing),'invalid':sum(r['invalid'] for r in results),'partial_tails':sum(r['partial_tails'] for r in results),'old_platform_state':'STOPPED','stop_reason':'USER_CANCELLED','target_gold_loaded':False,'counts':[{'benchmark':b,'cell_key':c,'recovered':sum((i,c) in seen for i,r in enumerate(inputs) if r['benchmark']==b),'total':COUNTS[b]} for b in BENCHMARKS for c in CELLS],'workers':results,'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(OUT/'recovery.json').write_text(json.dumps(summary,indent=2))
(OUT/'missing.json').write_text(json.dumps(missing))
(OUT/'successful_pairs.json').write_text(json.dumps([{'canonical_index':i,'cell_key':c} for i,c in sorted(seen)]))
print(json.dumps({k:v for k,v in summary.items() if k!='workers'},indent=2))
print('MEMORY_BY_CELL')
for c in CELLS:
 stats=[s for r in results for s in r['stats'] if s['cell_key']==c]
 print(c,json.dumps({'n':sum(s['n'] for s in stats),'tail8192_n':sum(s['length8192_n'] for s in stats),'max_generated':max(s['max_generated'] for s in stats),'peak_reserved_GiB':max(s['peak_reserved_bytes'] for s in stats)/2**30,'peak_allocated_GiB':max(s['peak_allocated_bytes'] for s in stats)/2**30,'elapsed_seconds_sum':sum(s['elapsed_seconds_sum'] for s in stats),'generated_tokens':sum(s['generated_tokens'] for s in stats)}))
