"""Prepare fresh cloud-only code scoring and small local report evidence."""
import json
from pathlib import Path
import tarfile
import shutil

P = Path(__file__).resolve().parent
repo = P.parents[2]
root = '/jindofs_temp/users/557030/tflt/phase12/gate_f/subset_20261101T1400'
oss = 'oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_f/subset_20261101T1400/'
croot = '/jindofs_temp/users/557030/tflt/phase12/gate_c/cpu_repair_20261101T0258_formal'
cconfig = json.loads((P.parent/'gate_c_cpu_repair_20261101T0258/formal/config.json').read_text())
config = dict(vendor_root='/jindofs_temp/users/557030/tflt/phase12/gate_b/v1_20261028T070002Z/vendor',
              inference_files=cconfig['inference_files'],seal=croot+'/sealed/blind_seal.json',
              records=croot+'/sealed/raw_and_extractions.jsonl',
              scoring_root='/jindofs_temp/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/scoring',
              executor='01a19744-72df-74f0-a538-38bf02592fcd',
              purpose='AutoLogi1000/LCB167 ×5，消费封存决定，namespace隔离评分，无GPU/重推/重提取',
              workers=4,source_commit='eedccbc92a4a4836909b7117c67828494cb52b5a',
              source_overlay=['src/tflt/loopscope/phase12_subset_scoring.py','scripts/loopscope/phase12_subset_score.py'])
def write(name,value):
    with (P/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
write('config.json',config)
write('deployment.json',dict(jindo_root=root,oss_root=oss))
shutil.copyfile(repo/'scripts/loopscope/phase12_subset_cpu_start.py',P/'start.py')
with tarfile.open(P/'payload.tar.gz','w:gz') as archive:
    for path in [repo/'src/tflt/__init__.py',repo/'src/tflt/config.py',*sorted((repo/'src/tflt/loopscope').glob('*.py')),repo/'scripts/loopscope/phase12_subset_score.py']:
        archive.add(path,arcname=str(path.relative_to(repo)))
sub=json.loads((P.parent/'gate_c_cpu_repair_20261101T0258/formal/submission.json').read_text())
sub.update(job_name='expr_p5_i4_sf_r_20261101220000',entry_file=root+'/start.py',training_start_params=' --root '+root,
           model_task_desc='LoopScope Phase12五基准评分：Qwen3-4B五组已封存结果，AutoLogi1000与LCB167各五组共5835条；复用B固定Python与namespace隔离，CPU-8四并发，先隔离probe再评分，输出完整分母成绩与错误分布，不推理不重提取。')
write('submission.json',sub)
cmd=['/Users/singularity/.local/bin/quakecmd','train']
for k,v in sub.items():cmd+=['--'+k,str(v)]
write('submit_command.json',cmd)
print(json.dumps({'root':root,'CPU':'CPU-8','workers':4,'job_name':sub['job_name']},ensure_ascii=False))
