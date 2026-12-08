import json, subprocess, ast
from pathlib import Path
from tflt.loopscope.phase13_runner import ARMS, load_panel, selected_cells
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]/'gate_c'
POOL=Path('../资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json').resolve()
pool=json.loads(POOL.read_text()); assert pool['target_gold_loaded'] is False
old=load_panel(BASE/'packing4_20261102T111103Z/panel.jsonl')
detail={p['identity'] for p in old if p['stratum']=='gpqa_main' and p['detailed_diagnostic']}
panel=[dict(panel_index=r['source_index'],stratum='gpqa_main',identity=r['identity'],source_index=r['source_index'],detailed_diagnostic=r['identity'] in detail) for r in pool['rows']]
def write(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2)
with (ROOT/'panel.jsonl').open('w') as f:
 for p in panel:f.write(json.dumps(p,ensure_ascii=False)+'\n')
load_panel(ROOT/'panel.jsonl','gpqa_full448')
byid={r['identity']:r for r in pool['rows']}; full={r['identity']:r for r in panel}
attempts=[BASE/'canary1_20261102T102729Z',BASE/'packing4_20261102T111103Z',BASE/'full16_20261102T145828Z/shard0',BASE/'full16_20261102T145828Z/shard1']
reused=[];env0=None;prepared=0
for attempt in attempts:
 cfg=json.loads((attempt/'experiment.json').read_text())
 assert cfg['source_commit']=='bf308cecf7551a66615523d5b446416d57549d9b'
 prepared_path=attempt/'readback/bootstrap/prepared_inputs.jsonl'
 if not prepared_path.exists():prepared_path=ROOT/(attempt.name+'-prepared_inputs.jsonl')
 for line in prepared_path.read_text().splitlines():
  x=json.loads(line)
  if x['stratum']!='gpqa_main':continue
  r=byid[x['identity']]; assert x['prompt']==r['prompt'] and x['input_ids']==r['input_ids'];prepared+=1
 for w in (attempt/'readback/runs').glob('worker-*'):
  args=json.loads((w/'command_args.json').read_text());assert args['cells']==selected_cells()
  env=json.loads((w/'env.json').read_text())
  signature={k:env[k] for k in ['model','model_dir','model_revision','tokenizer_revision','dtype','python','gpu','cuda','versions','native_eos_ids','batch_size']}
  if env0 is None:env0=signature
  assert signature==env0
  for path in (w/'records').glob('*.jsonl'):
   x=json.loads(path.read_text())
   if x['stratum']!='gpqa_main':continue
   r=byid[x['identity']];p=full[x['identity']]
   assert x['status']=='OK' and x['target_gold_loaded'] is False
   assert x['input_token_ids']==r['input_ids'] and x['source_index']==r['source_index']
   assert x['detailed_diagnostic']==p['detailed_diagnostic'] and x['max_new_tokens']==8192
   reused.append(dict(identity=x['identity'],cell_key=x['cell_key'],old_panel_index=x['panel_index'],panel_index=p['panel_index'],raw_record=str(path.resolve()),attempt=str(attempt.resolve())))
keys={(r['identity'],r['cell_key']) for r in reused};assert len(keys)==len(reused)==768
pairs=[dict(panel_index=p['panel_index'],identity=p['identity'],cell_key=a) for p in panel for a in ARMS if (p['identity'],a) not in keys];assert len(pairs)==1920
# Alternate identities, preserving all six arms on each node; 160 identities/node.
missing=[p for p in panel if (p['identity'],'Native') not in keys]
shards=[[dict(panel_index=p['panel_index'],identity=p['identity'],cell_key=a) for p in missing[n::2] for a in ARMS] for n in range(2)]
assert all(len(s)==960 for s in shards)
assert not ({(p['identity'],p['cell_key']) for p in shards[0]} & {(p['identity'],p['cell_key']) for p in shards[1]})
short=sorted(pool['rows'],key=lambda r:(len(r['input_ids']),r['source_index']))[:2]
write(ROOT/'reuse_mapping.json',reused);write(ROOT/'new_pairs.json',pairs)
for n in range(2):
 write(ROOT/f'node-{n}-pairs.json',shards[n])
 r=short[n];write(ROOT/f'node-{n}-preflight-pairs.json',[dict(panel_index=r['source_index'],identity=r['identity'],cell_key=a) for a in ARMS])
# Direct AST equality for generation functions, direct source equality for all scientific dependencies.
oldsrc=subprocess.check_output(['git','show','bf308ce:src/tflt/loopscope/phase13_runner.py'],text=True)
newsrc=Path('src/tflt/loopscope/phase13_runner.py').read_text()
func=lambda s:{n.name:ast.dump(n) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
a,b=func(oldsrc),func(newsrc)
for name in ['selected_cells','prepare_row','extract','loop_config','acquire']:assert a[name]==b[name],name
files=['src/tflt/loopscope/'+n for n in ['phase13_runtime.py','phase11_adapter.py','phase11_instruct2507.py','phase11_s2.py','phase12_pipeline.py']]+['scripts/loopscope/phase12_worker.py']
for p in files:assert subprocess.check_output(['git','show','bf308ce:'+p])==Path(p).read_bytes(),p
write(ROOT/'compatibility.json',dict(status='OLD_768_COMPATIBLE_PENDING_NEW_RUNTIME_READBACK',old_pairs=768,new_pairs=1920,total_pairs=2688,prepared_gpqa_rows_checked=prepared,old_runtime=env0,cells=selected_cells(),scientific_functions_unchanged=['selected_cells','prepare_row','extract','loop_config','acquire'],unchanged_dependencies=files,gold_accessed=False,scope='development_extension_not_independent_validation'))
print('768 compatible preserved references; 1920 new; nodes960+960; full2688; no gold')
