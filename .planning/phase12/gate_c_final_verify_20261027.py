import collections,concurrent.futures,csv,datetime,json,math,statistics,subprocess,sys
from pathlib import Path
ROOT=Path.cwd();sys.path.insert(0,str(ROOT/'src'))
from tflt.loopscope.phase12_pipeline import BENCHMARKS,CELLS,COUNTS,selected_cells
from tflt.loopscope.phase12_scoring import extract
for name in ('src/tflt/loopscope/phase12_pipeline.py','src/tflt/loopscope/phase12_scoring.py'):
 assert (ROOT/name).read_bytes()==subprocess.check_output(['git','show','061a7213cb5e69708b6caf8a3a3adee07df2ad41:'+name]),name
BASE='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/'
C2=BASE+'gate_c/c2_20261027T013308Z/'
FLAGS=['--quiet','--endpoint','oss-cn-zhangjiakou.aliyuncs.com','--retry-times','0','--connect-timeout','5','--read-timeout','60']
OUT=ROOT/'.planning/phase12/gate_c_final_evidence_20261027';OUT.mkdir(exist_ok=False)
def lines(uri):
 p=subprocess.Popen(['/Users/singularity/.local/bin/ossutil','cat',uri,*FLAGS],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 for line in p.stdout:
  if line.strip():yield line
 err=p.stderr.read();code=p.wait()
 if code:raise RuntimeError('OSS read failed '+uri+' '+err.decode()[-200:])
def obj(key):
 p=subprocess.run(['/Users/singularity/.local/bin/ossutil','cat',C2+key,*FLAGS],capture_output=True,text=True);p.check_returncode();return key,json.loads(p.stdout)
metadata_keys=['formal_complete.json','sealed/phase_seal.json']+[f'sealed/{b}_seal.json' for b in BENCHMARKS]+[f'runs/node-{n:02d}/{name}.json' for n in range(2) for name in ('complete','workers','topology')]+[f'runs/worker-{rank:02d}-slot-{slot:02d}/{name}.json' for rank in range(16) for slot in range(2) for name in ('summary','env','command_args')]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:metadata=dict(pool.map(obj,metadata_keys))
(OUT/'cloud_metadata.json').write_text(json.dumps(metadata,indent=2))
assert metadata['formal_complete.json']['source_commit']=='061a7213cb5e69708b6caf8a3a3adee07df2ad41'
assert metadata['sealed/phase_seal.json']['configuration_samples']==42915
assert sum(metadata[f'runs/worker-{rank:02d}-slot-{slot:02d}/summary.json']['completed'] for rank in range(16) for slot in range(2))==26792
for rank in range(16):
 for slot in range(2):
  prefix=f'runs/worker-{rank:02d}-slot-{slot:02d}'
  summary,env,args=(metadata[prefix+'/'+name+'.json'] for name in ('summary','env','command_args'))
  assert summary['status']=='RAW_COMPLETE' and summary['completed']==summary['assigned_count'] and summary['oom_count']==0
  assert env['gpu']=='NVIDIA A100-SXM4-80GB' and env['dtype']=='torch.bfloat16' and env['packing']==2
  assert args['effective_generation']==dict(do_sample=False,num_beams=1,repetition_penalty=1.0,use_cache=True,max_new_tokens=8192,eos_token_id=[151645,151643])
for n in range(2):assert metadata[f'runs/node-{n:02d}/complete.json']['exit_codes']==[0]*16
inputs=[]
for b in BENCHMARKS:
 rows=[json.loads(line) for line in lines(BASE+'data/gate_a_20261026T0910Z/inference/'+b+'.jsonl')]
 assert len(rows)==COUNTS[b] and all(not {'target','gold','correct','score','solution'}.intersection(r) for r in rows)
 inputs.extend(rows)
prior=json.loads((ROOT/'.planning/phase12/gate_c_recovery_c1_20261027_r1/successful_pairs.json').read_text())
prior_set={(r['canonical_index'],r['cell_key']) for r in prior};assert len(prior_set)==16123
cells=selected_cells()
def summary(values):
 values=sorted(values)
 def pct(q):
  p=(len(values)-1)*q;i=int(p);return values[i]+(p-i)*(values[min(i+1,len(values)-1)]-values[i])
 return dict(n=len(values),min=values[0],max=values[-1],mean=statistics.mean(values),p50=pct(.5),p95=pct(.95),p99=pct(.99))
def verify_bench(bench):
 expected=[(i,c) for i,row in enumerate(inputs) if row['benchmark']==bench for c in CELLS]
 pairs=[];prompt_ids={};stats={c:dict(generated=[],elapsed=[],prefill=[],allocated=[],reserved=[],end=collections.Counter(),extraction=collections.Counter(),prior_n=0,new_n=0) for c in CELLS}
 task_counts=collections.Counter();extraction_checks=0
 for line in lines(C2+'sealed/'+bench+'_sealed.jsonl'):
  assert line.endswith(b'\n'),'partial sealed line'
  r=json.loads(line);i,c=r['canonical_index'],r['cell_key'];pair=(i,c)
  assert pair==expected[len(pairs)],'sealed identity/order differs'
  assert r['status']=='OK' and r['identity']==inputs[i]['identity'] and r['task']==inputs[i]['task'] and r['benchmark']==bench
  assert r['cell']==cells[c] and r['seed']==20261026+i and r['world_size']==16 and r['rank']==(i*5+CELLS.index(c))%16
  assert r['target_gold_loaded'] is False and not {'gold','target','correct','score'}.intersection(r)
  assert len(r['generated_token_ids'])==r['generated_token_count'] and 0<r['generated_token_count']<=8192
  assert r['max_new_tokens']==8192 and r['eos_reached']==(r['generated_token_ids'][-1] in (151645,151643))
  assert r['truncated']==(not r['eos_reached']) and (r['eos_reached'] or r['generated_token_count']==8192)
  assert r['end_reason']==('eos' if r['eos_reached'] else 'length_limit')
  assert r['prompt_token_length']==len(r['input_token_ids']) and r['prompt_token_length']+8192<=262144
  token_tuple=tuple(r['input_token_ids'])
  if i not in prompt_ids:prompt_ids[i]=token_tuple
  else:assert prompt_ids[i]==token_tuple,'five-cell input tokens differ'
  assert isinstance(r['raw_completion'],str) and isinstance(r['generated_text_with_special_tokens'],str)
  assert extract(inputs[i],r['raw_completion'])==r['extraction'],'saved blind extraction differs from acquisition v1'
  extraction_checks+=1
  runtime=r['runtime_evidence'];multiplier=1 if c=='native' else cells[c]['k']+1
  assert runtime['calls_per_forward_per_layer']==multiplier and runtime['cache_growth_closed'] is True
  assert runtime['spectral_runtime_created']==(cells[c]['arm']=='Online')
  for count in runtime['original_layer_calls'].values():
   assert count['prefill']==runtime['prefill_count']*multiplier and count['decode']==runtime['decode_count']*multiplier
  s=stats[c];s['generated'].append(r['generated_token_count']);s['elapsed'].append(r['elapsed_seconds']);s['prefill'].append(r['prompt_token_length']);s['allocated'].append(r['peak_allocated_bytes']);s['reserved'].append(r['peak_reserved_bytes']);s['end'][r['end_reason']]+=1;s['extraction'][r['extraction']['extraction_status']]+=1
  s['prior_n' if pair in prior_set else 'new_n']+=1;task_counts[(r['task'],c)]+=1;pairs.append(pair)
 assert pairs==expected and len(pairs)==COUNTS[bench]*5
 report=[]
 for c,s in stats.items():
  report.append(dict(benchmark=bench,cell_key=c,n=len(s['generated']),prior_n=s['prior_n'],new_n=s['new_n'],generated_tokens=summary(s['generated']),prompt_tokens=summary(s['prefill']),record_elapsed_seconds=summary(s['elapsed']),elapsed_sum_seconds=sum(s['elapsed']),generated_token_sum=sum(s['generated']),peak_allocated_GiB=max(s['allocated'])/2**30,peak_reserved_GiB=max(s['reserved'])/2**30,end_reasons=dict(s['end']),blind_extraction_v1=dict(s['extraction'])))
 return dict(benchmark=bench,n=len(pairs),identities=len(prompt_ids),identities_times_cells_complete=True,identical_five_cell_inputs=True,extraction_recomputed_matches=extraction_checks,stats=report,task_counts=[dict(task=t,cell_key=c,n=n) for (t,c),n in task_counts.items()])
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:reports=list(pool.map(verify_bench,BENCHMARKS))
rows=[s for report in reports for s in report['stats']]
result={'schema':'loopscope.phase12.gate_c.full_acquisition_verification.v1','observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'total':sum(r['n'] for r in reports),'prior_n':sum(r['prior_n'] for r in rows),'new_n':sum(r['new_n'] for r in rows),'benchmarks':reports,'target_gold_loaded':False,'scientific_parameters_verified':True,'source_model':'UNVERIFIED_OSS_COPY','blind_extraction_version':'acquisition_v1_original; user-selected scoring_v2 belongs to later scoring Gate, not C','full_raw_token_identity_closure':True,'worker_oom_count':0,'all_worker_exit_codes_zero':True,'per_record_elapsed_not_physical_gpu_billing':True}
assert result['total']==42915 and result['prior_n']==16123 and result['new_n']==26792
(OUT/'full_acquisition_verification.json').write_text(json.dumps(result,indent=2))
with (OUT/'cell_health.csv').open('x') as h:
 fields=['benchmark','cell_key','n','prior_n','new_n','generated_mean','generated_p95','generated_max','eos_n','truncated_n','extraction_ok_n','elapsed_mean_seconds','peak_reserved_GiB']
 writer=csv.DictWriter(h,fieldnames=fields,lineterminator="\n");writer.writeheader()
 for s in rows:writer.writerow(dict(benchmark=s['benchmark'],cell_key=s['cell_key'],n=s['n'],prior_n=s['prior_n'],new_n=s['new_n'],generated_mean=s['generated_tokens']['mean'],generated_p95=s['generated_tokens']['p95'],generated_max=s['generated_tokens']['max'],eos_n=s['end_reasons'].get('eos',0),truncated_n=s['end_reasons'].get('length_limit',0),extraction_ok_n=s['blind_extraction_v1'].get('ok',0),elapsed_mean_seconds=s['record_elapsed_seconds']['mean'],peak_reserved_GiB=s['peak_reserved_GiB']))
print(json.dumps({k:v for k,v in result.items() if k!='benchmarks'},indent=2))
for s in rows:print(s['benchmark'],s['cell_key'],s['n'],'eos',s['end_reasons'],'extraction_v1',s['blind_extraction_v1'],'reservedGiB',round(s['peak_reserved_GiB'],3))
