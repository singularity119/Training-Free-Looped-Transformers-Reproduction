import datetime,io,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
base=ROOT.parents[1]/'gate_c/full16_20261102T145828Z/shard0'
config=json.loads((base/'experiment.json').read_text());submission=json.loads((base/'submission.json').read_text())
raw=subprocess.check_output(['git','archive',commit,'src','scripts','configs'])
for mode in ['preflight','formal']:
 p=ROOT/mode;p.mkdir()
 cloud='/jindofs_temp/users/557030/tflt/phase13/gpqa_full/'+ROOT.name+'/'+mode
 for n in range(2):
  node=p/f'node-{n}';node.mkdir()
  c=dict(config,source_commit=commit,panel_mode='gpqa_full448',mode=mode,active_gpu_indices=[0] if mode=='preflight' else list(range(8)),packing=1 if mode=='preflight' else 6,timeout_seconds=1740 if mode=='preflight' else 21600)
  (node/'experiment.json').write_text(json.dumps(c,ensure_ascii=False,indent=2))
  (node/'pairs.json').write_bytes((ROOT/f'node-{n}-{ "preflight-pairs" if mode=="preflight" else "pairs"}.json').read_bytes())
  (node/'panel.jsonl').write_bytes((ROOT/'panel.jsonl').read_bytes())
  with tarfile.open(fileobj=io.BytesIO(raw)) as src,tarfile.open(node/'runtime.tar.gz','w:gz') as dest:
   for member in src.getmembers():dest.addfile(member,src.extractfile(member) if member.isfile() else None)
   data=json.dumps(dict(source_commit=commit,source_branch='loopscope',source_policy='immutable Git revision; existing working-tree dirty excluded')).encode();info=tarfile.TarInfo('bundle-info.json');info.size=len(data);dest.addfile(info,io.BytesIO(data))
 for name in ['phase13_multinode_start.py','phase13_start.py']:(p/name).write_bytes(subprocess.check_output(['git','show',commit+':scripts/loopscope/'+name]))
 stamp=datetime.datetime.now().strftime('%Y%m%d%H%M%S')
 s=dict(submission,train_node_num=16,quota_project='a100_agi_large_16',job_name=f'expr_g{ "p" if mode=="preflight" else "f"}_i4_v1_r_{stamp}',entry_file=cloud+'/phase13_multinode_start.py',training_start_params=' --root '+cloud,model_task_desc=('GPQA Main448六组双机预检：Qwen3-4B-Instruct-2507，单任务16张A100，每节点实际1worker执行独立短题六组，核验真实rank/输入/运行环境/隔离输出；29分钟程序限时，结果不计正式生成。' if mode=='preflight' else 'GPQA Main448六组开发扩展：Qwen3-4B-Instruct-2507原greedy/8192配方，单任务双机16张A100每卡6worker，新生成1920条并复用已核验768条，完整覆盖2688；输出无gold原始生成及诊断。'))
 (p/'submission.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
 (p/'submit_once.py').write_bytes((base/'submit_once.py').read_bytes())
 (p/'deployment.json').write_text(json.dumps(dict(cloud_root=cloud,oss_root=cloud.replace('/jindofs_temp/','oss://sampool-bucket/deltalake/other_sample/'),source_commit=commit,allocated_gpus=16,active_gpus=2 if mode=='preflight' else 16,expected_pairs=12 if mode=='preflight' else 1920,formal_runtime_estimate_hours=[1,2],preflight_program_gpu_hours_upper_bound=16*1740/3600),indent=2))
print(commit)
