"""Prepare authorized single-node eight-A100 recovery."""
import datetime,json,shutil,sys,importlib.util
from pathlib import Path
B=Path(__file__).resolve().parent
old=B/'repair4_20261116164619'
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
root=B/('repair5_'+stamp);root.mkdir();pkg=root/'package'
shutil.copytree(old/'package',pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
cloud='/jindofs_temp/users/557030/tflt/phase13/logiqa_bbh18_20261110/'+root.name
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
c=json.loads((pkg/'runtime_config.json').read_text());prev=c['output_dir'].removesuffix('/output')
c={k:v.replace(prev,cloud) if isinstance(v,str) else v for k,v in c.items()}
c.update(train_node_num=8,attempt_id='repair5',runtime_dir='/tmp/logiqa-bbh-repair5-'+stamp+'-cu121');save(pkg/'runtime_config.json',c)
f=pkg/'bootstrap.py';s=f.read_text().replace("config['train_node_num'] != 16","config['train_node_num'] != 8").replace('fixed sixteen-card','fixed eight-card').replace("int(os.environ['WORLD_SIZE']) != 16","int(os.environ['WORLD_SIZE']) != 8").replace('rank < 16','rank < 8').replace('expected two eight-GPU nodes','expected one eight-GPU node');f.write_text(s)
f=pkg/'runtime/scripts/loopscope/phase13_multinode_start.py';s=f.read_text().replace('world != 16','world != 8').replace('WORLD_SIZE=16','WORLD_SIZE=8');f.write_text(s)
f=pkg/'runtime/scripts/loopscope/phase13_mmlupro_start.py';s=f.read_text().replace("('A100-8x-640G', 16,", "('A100-8x-640G', 8,").replace('fixed 16-A100','fixed 8-A100').replace('node in (0, 1)','node == 0').replace('16*packing','8*packing');f.write_text(s)
s=json.loads((old/'submission.json').read_text());s.update(train_node_num=8,code_url='git@gitlab.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git hxt-tflt',job_name='expr_lb_i4_v1_r_'+stamp,entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute',model_task_desc='Qwen3-4B-Instruct-2507旧OSS模型LogiQA+BBH十八组补缺2836条。hxt-tflt分支，a100_agi_large_32总8A100单机48独立worker，每卡6，batch1 BF16 greedy8192。冻结OSS运行包，原任务用户已终止。')
assert len(s['entry_file'].encode())<=98
save(root/'submission.json',s);shutil.copyfile(old/'submit_once.py',root/'submit_once.py');shutil.copyfile(old/'reuse_mapping.json',root/'reuse_mapping.json')
save(root/'deployment.json',dict(package=str(pkg),mount_root=cloud,oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),new_pairs=2836,retained_original=3308,completed_repair2=3072))
sys.path[:0]=[str(pkg/'runtime/src'),str(pkg/'runtime/scripts/loopscope')]
import phase13_mmlupro_start as m
m.validate_config(c)
rows=[json.loads(x) for x in (pkg/'panel.jsonl').read_text().split('\n') if x]
manifest=json.loads((pkg/'plan_manifest.json').read_text());pairs=json.loads((pkg/'pairs.json').read_text())
assert len(pairs)==2836 and (pkg/'pairs.json').read_bytes()==(old/'package/pairs.json').read_bytes()
gw={g['group_id']:g['wave'] for g in manifest['groups']}
works=[x for wave in (1,2) if any(gw[p['group_id']]==wave for p in pairs) for rank,world,gpu in m.worker_bindings(0,6) for x in m.assignments(rows,manifest,wave,world,rank,[p for p in pairs if gw[p['group_id']]==wave])]
assert len(works)==2836,len(works)
assert len({json.dumps(x,sort_keys=True) for x in works})==2836
for rank in range(8):assert m.node_binding(dict(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='8',LOCAL_WORLD_SIZE='8'))==(0,rank==0)
save(root/'routing_verification.json',dict(unique_pairs=2836,assigned_pairs=len(works),workers=48,gpus=8,previous_job_status='STOPPED',branch='hxt-tflt'))
print(root)
