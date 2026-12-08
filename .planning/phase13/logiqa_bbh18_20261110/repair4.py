"""Replace removed packaging branch, preserving inference package and2836 pairs."""
import datetime,json,shutil
from pathlib import Path
B=Path(__file__).resolve().parent;old=B/'repair3_20261116163344'
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
root=B/('repair4_'+stamp);root.mkdir();pkg=root/'package'
shutil.copytree(old/'package',pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
cloud='/jindofs_temp/users/557030/tflt/phase13/logiqa_bbh18_20261110/'+root.name
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
c=json.loads((pkg/'runtime_config.json').read_text());oldcloud=c['output_dir'].removesuffix('/output')
c={k:v.replace(oldcloud,cloud) if isinstance(v,str) else v for k,v in c.items()}
c.update(attempt_id='repair4',runtime_dir='/tmp/logiqa-bbh-repair4-'+stamp+'-cu121');save(pkg/'runtime_config.json',c)
s=json.loads((old/'submission.json').read_text())
s.update(job_name='expr_lb_i4_v1_r_'+stamp,code_url='git@gitlab.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git hxt-aigc',entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute',model_task_desc='Qwen3-4B-Instruct-2507旧OSS模型LogiQA256+BBH256十八组补缺2836条。上次平台打包因hxt分支不存在失败，本次改为已核实存在的hxt-aigc，仅作平台打包来源；实际推理仍加载冻结OSS运行包。a100_agi_large_32总16A100，每卡6独立batch1，BF16/greedy8192不变。')
save(root/'submission.json',s);shutil.copyfile(old/'submit_once.py',root/'submit_once.py');shutil.copyfile(old/'reuse_mapping.json',root/'reuse_mapping.json')
save(root/'deployment.json',dict(package=str(pkg),mount_root=cloud,oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),new_pairs=2836,retained_original=3308,completed_repair2=3072))
save(root/'repair_evidence.json',dict(cause='Remote branch hxt not found in upstream origin',source='User-provided platform packaging log2026-11-16 16:34:24',verified_packaging_branch='hxt-aigc',verified_packaging_commit='1d3be705fb87457fa7d9295f3a74dbe4b89eeb9f',inference_code='unchanged mounted frozen runtime',previous_task=5086656,previous_job=4502484))
assert (pkg/'pairs.json').read_bytes()==(old/'package/pairs.json').read_bytes()
assert len(json.loads((pkg/'pairs.json').read_text()))==2836
for f in (old/'package/runtime').rglob('*'):
    if f.is_file() and '__pycache__' not in str(f):assert f.read_bytes()==(pkg/'runtime'/f.relative_to(old/'package/runtime')).read_bytes()
print(root)
