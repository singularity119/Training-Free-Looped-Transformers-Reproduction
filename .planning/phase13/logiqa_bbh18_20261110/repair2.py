"""Fix the same shared-ancestor race at bootstrap, retaining disjoint3072 pairs."""
import datetime
import json
from pathlib import Path
import shutil
BASE=Path(__file__).resolve().parent
old=BASE/'repair1_20261110171835'
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
root=BASE/('repair2_'+stamp);root.mkdir();pkg=root/'package'
shutil.copytree(old/'package',pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
cloud='/jindofs_temp/users/557030/tflt/phase13/logiqa_bbh18_20261110/'+root.name
c=json.loads((pkg/'runtime_config.json').read_text());oldcloud=c['output_dir'].removesuffix('/output')
c={k:v.replace(oldcloud,cloud) if isinstance(v,str) else v for k,v in c.items()}
c.update(attempt_id='repair2',runtime_dir='/tmp/logiqa-bbh-repair2-'+stamp+'-cu121')
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
save(pkg/'runtime_config.json',c)
b=pkg/'bootstrap.py';s=b.read_text();needle="    evidence.mkdir(parents=True, exist_ok=False)"
fix='''    # Only node0 creates the shared bootstrap ancestor on Jindo.
    if node == 0:
        evidence.parent.mkdir(parents=True, exist_ok=False)
    else:
        parent_deadline = time.monotonic() + 120
        while not evidence.parent.is_dir():
            if time.monotonic() >= parent_deadline:
                raise TimeoutError('bootstrap shared parent not visible')
            time.sleep(0.5)
    evidence.mkdir(parents=False, exist_ok=False)'''
assert s.count(needle)==1;b.write_text(s.replace(needle,fix))
submit=json.loads((old/'submission.json').read_text())
submit.update(job_name='expr_lb_i4_v1_r_'+stamp,entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute',model_task_desc='Qwen3-4B-Instruct-2507旧OSS模型LogiQA256+BBH256十八组续跑，固定补失败节点3072条。此次同时修复bootstrap及生成阶段Jindo共享父目录并发创建；16A100每卡6独立batch1，BF16/greedy8192不变。旧8卡继续独立分片，用户允许临时总24卡，输出与旧任务互不重叠。')
save(root/'submission.json',submit);shutil.copyfile(old/'submit_once.py',root/'submit_once.py')
for name in ('reuse_mapping.json','surviving_node_pairs.json'):shutil.copyfile(old/name,root/name)
save(root/'deployment.json',dict(package=str(pkg),mount_root=cloud,oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),new_pairs=3072,reused_pairs='old formal1 firstwave3072 + live node1 wave2 up to3072'))
print(root)
