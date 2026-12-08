import json,subprocess,tarfile
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3]
def git(*args):return subprocess.check_output(['git','-C',str(R),*args])
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 commits=['5fc00f0','ba218fc','4d9bd14','b1130f8','bf308ce','fbe7f04']
 core=['src/tflt/config.py','src/tflt/strategies.py','src/tflt/wrapper.py','src/tflt/cache.py','src/tflt/loopscope/phase11_adapter.py']
 equality=[]
 for c in commits:
  full=git('rev-parse',c).decode().strip()
  for p in core:
   source=git('show',c+':'+p);latest=git('show','fbe7f04:'+p)
   equality.append({'commit':full,'path':p,'equal_current_producer':source==latest})
   if c in ['ba218fc','fbe7f04']:
    folder=H/'source_views'/c;folder.mkdir(parents=True,exist_ok=True)
    (folder/(p.replace('/','__')+'.txt')).write_text('\n'.join(f'{i}: {l}' for i,l in enumerate(source.decode().splitlines(),1))+'\n')
 assert all(x['equal_current_producer'] for x in equality)
 save('core_source_equality.json',equality)
 # Actual local deployment bundles, compare bytes directly, no digests.
 bundles=[*sorted((R/'.planning/phase13/gate_c').glob('*/runtime.tar.gz')),*sorted((R/'.planning/phase13/gate_c').glob('*/shard*/runtime.tar.gz')),*sorted((R/'.planning/phase13/gpqa_full/expand_20261103T024500Z/formal_r1').glob('node-*/runtime.tar.gz'))]
 paths=core+['src/tflt/loopscope/phase13_runtime.py','src/tflt/loopscope/phase13_runner.py','scripts/loopscope/phase13_worker.py']
 bundle_checks=[]
 for p in bundles:
  if 'preflight' in str(p):continue
  with tarfile.open(p) as t:
   for f in paths:
    content=t.extractfile(f).read();latest=git('show','fbe7f04:'+f)
    # Runner/worker later added explicit panel support; compare old producer too.
    old=git('show','bf308ce:'+f)
    bundle_checks.append({'bundle':str(p),'path':f,'equal_fbe7f04':content==latest,'equal_bf308ce':content==old})
 save('bundle_direct_comparisons.json',bundle_checks)
 members=json.loads((R/'.planning/phase13/gpqa_partial_parse/20261103_snapshot/members.json').read_text());loops=[m for m in members if m['cell_key']=='LoopK2'];assert len(loops)==446
 evidence=[]
 for m in loops:
  r=json.loads(Path(m['raw_record']).read_text());d=r['diagnostics'];proof=r['runtime_evidence'];n=proof['decode_count']
  assert proof['window_zero_based_inclusive']==[15,18] and proof['boundaries']==[15,19] and proof['calls_per_forward_per_layer']==3 and proof['prefill_count']==1 and proof['cache_growth_closed']
  assert proof['last_cache_length']==r['prompt_token_length']+n
  assert len(d['prefill'])==2 and d['fit_count']==2 and d['decode_refits']==0 and d['legacy_c2_additional_prefill_fits']==0
  assert all(x['update_norm']==0 and x['projection_energy']==0 and x['norm_before']==x['norm_after'] for x in d['prefill'])
  for z in d['decode'].values():
   assert z['count']==n and z['maxima']['update_norm']==z['sums']['update_norm']==0 and z['sums']['norm_before']==z['sums']['norm_after']
  for z in proof['original_layer_calls'].values():assert z['prefill']==3 and z['decode']==3*n
  evidence.append({'identity':m['identity'],'origin':m['origin'],'raw_record':m['raw_record'],'decode_forwards':n,'prefill_diagnostic_fits':2,'residual_update_norm_max':0,'prefill_calls_per_layer':3,'decode_calls_per_layer':3*n,'cache_growth_closed':True})
 save('actual_LoopK2_evidence.json',evidence)
 save('core_summary.json',{'commits_compared':commits,'core_files_equal_all':True,'core_file_comparisons':len(equality),'deployment_bundle_count':len({x['bundle'] for x in bundle_checks}),'all_bundle_core_equal':all(x['equal_fbe7f04'] for x in bundle_checks if x['path'] in core),'all_bundle_runtime_equal':all(x['equal_fbe7f04'] for x in bundle_checks if x['path'].endswith('phase13_runtime.py')),'LoopK2_records_checked':len(evidence),'by_origin':dict(Counter(x['origin'] for x in evidence)),'decode_forwards_total':sum(x['decode_forwards'] for x in evidence),'all_logged_residual_updates_zero':True,'all_layer_calls_and_cache_growth_match':True,'no_inference_executed':True})
 print((H/'core_summary.json').read_text())
if __name__=='__main__':main()
