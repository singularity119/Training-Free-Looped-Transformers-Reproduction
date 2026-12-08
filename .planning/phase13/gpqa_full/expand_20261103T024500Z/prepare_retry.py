import json,subprocess,tarfile,io,datetime,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
missing=json.loads((ROOT/'partial_verification/missing-pairs.json').read_text());assert len(missing)==55
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();p=ROOT/'repair_r2';p.mkdir()
cloud='/jindofs_temp/users/557030/tflt/phase13/gpqa_full/'+ROOT.name+'/repair_r2'
raw=subprocess.check_output(['git','archive',commit,'src','scripts','configs'])
for n in range(2):
 node=p/f'node-{n}';node.mkdir()
 c=json.loads((ROOT/'formal_r1'/f'node-{n}'/'experiment.json').read_text());c.update(source_commit=commit,active_gpu_indices=list(range(4)),timeout_seconds=7200)
 (node/'experiment.json').write_text(json.dumps(c,indent=2));(node/'pairs.json').write_text(json.dumps(missing[n::2],ensure_ascii=False,indent=2));assert len(missing[n::2])>=24
 (node/'panel.jsonl').write_bytes((ROOT/'panel.jsonl').read_bytes())
 with tarfile.open(fileobj=io.BytesIO(raw)) as src,tarfile.open(node/'runtime.tar.gz','w:gz') as dest:
  for member in src.getmembers():dest.addfile(member,src.extractfile(member) if member.isfile() else None)
  data=json.dumps(dict(source_commit=commit,source_branch='loopscope',source_policy='immutable Git revision; existing working-tree dirty excluded')).encode();info=tarfile.TarInfo('bundle-info.json');info.size=len(data);dest.addfile(info,io.BytesIO(data))
for src,dst in [('phase13_multinode_start.py','start.py'),('phase13_start.py','phase13_start.py')]:
 (p/dst).write_bytes(subprocess.check_output(['git','show',commit+':scripts/loopscope/'+src]))
s=json.loads((ROOT/'formal_r1/submission.json').read_text());s.update(job_name='expr_gr_i4_v1_r_'+datetime.datetime.now().strftime('%Y%m%d%H%M%S'),entry_file=cloud+'/start.py',training_start_params=' --root '+cloud,model_task_desc='GPQA Main448六组缺失补跑：修复双机完成回执短暂不可见后的收尾失败，保留已验收1865新条及旧768条，只补55条。原Qwen3-4B-Instruct-2507/greedy/8192；16A100申请、8实际活跃卡每卡6worker，输出无gold原始生成及诊断。用户已跳过GPU预检。')
(p/'submission.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));shutil.copyfile(ROOT/'formal_r1/submit_once.py',p/'submit_once.py')
(p/'deployment.json').write_text(json.dumps(dict(cloud_root=cloud,oss_root=cloud.replace('/jindofs_temp/','oss://sampool-bucket/deltalake/other_sample/'),source_commit=commit,allocated_gpus=16,active_gpus=8,packing=6,workers=48,expected_pairs=55,retained_new_pairs=1865,retained_original_pairs=768),indent=2))
print('repair_r2 ready',commit,55)
