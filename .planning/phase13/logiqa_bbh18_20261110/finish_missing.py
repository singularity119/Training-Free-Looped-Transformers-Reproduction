"""Stage remaining pairs using the now-successful repair2 runtime."""
import datetime,json,shutil
from pathlib import Path
B=Path(__file__).resolve().parent
old=B/'formal1_20261110150825';previous=B/'repair2_20261110174044'
valid=json.loads((old/'valid_raw_mapping.json').read_text())
done={(r['source_index'],r['group_id']) for r in valid}
completed=json.loads((previous/'package/pairs.json').read_text())
assert len(completed)==3072
done.update((r['source_index'],r['group_id']) for r in completed)
allpairs=json.loads((old/'package/pairs.json').read_text())
pairs=[r for r in allpairs if (r['source_index'],r['group_id']) not in done]
assert len(done)+len(pairs)==9216 and pairs
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
root=B/('repair3_'+stamp);root.mkdir();pkg=root/'package';shutil.copytree(previous/'package',pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
cloud='/jindofs_temp/users/557030/tflt/phase13/logiqa_bbh18_20261110/'+root.name
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
c=json.loads((pkg/'runtime_config.json').read_text());oldcloud=c['output_dir'].removesuffix('/output')
c={k:v.replace(oldcloud,cloud) if isinstance(v,str) else v for k,v in c.items()}
c.update(attempt_id='repair3',runtime_dir='/tmp/logiqa-bbh-repair3-'+stamp+'-cu121')
save(pkg/'runtime_config.json',c);save(pkg/'pairs.json',pairs)
s=json.loads((previous/'submission.json').read_text())
s.update(job_name='expr_lb_i4_v1_r_'+stamp,entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute',model_task_desc=f'Qwen3-4B-Instruct-2507旧OSS模型LogiQA256+BBH256十八组补缺推理：保留原任务有效输出及已完成repair2，仅补剩余{len(pairs)}条。复用已成功的双阶段目录初始化修复，a100_agi_large_32总16A100，每卡6独立batch1，BF16/greedy8192不变，输出供v1封存评分。')
save(root/'submission.json',s);shutil.copyfile(previous/'submit_once.py',root/'submit_once.py')
save(root/'deployment.json',dict(package=str(pkg),mount_root=cloud,oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),new_pairs=len(pairs),retained_original=len(valid),completed_repair2=3072))
save(root/'reuse_mapping.json',valid)
print(root);print('missing',len(pairs),'retained',len(done))
