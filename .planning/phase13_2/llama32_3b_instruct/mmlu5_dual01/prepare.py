import collections
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import pyarrow.parquet as pq

root = Path(__file__).resolve().parent
reference = Path('资产/报告/phase15_router/qwen35_w13_fivebench')
old = root.parent / 'gate_e_1519_19'
pkg = root / 'package'
pkg.mkdir(exist_ok=True)
selection = json.loads((reference / 'mmlu_selection.json').read_text())
for split in ['dev','test']:
    name = split+'.parquet'
    assert hashlib.sha256((root/'data'/name).read_bytes()).hexdigest()==selection['source_sha256'][name]
tests = pq.read_table(root/'data/test.parquet',columns=['subject','question','choices']).to_pylist()
dev = pq.read_table(root/'data/dev.parquet').to_pylist()
original = [r for r in map(json.loads,(reference/'package/panel.jsonl').open()) if r['benchmark']=='mmlu']
assert len(original)==428 and len(selection['test_indices'])==57
assert [r['source_index'] for r in original]==[i for ids in selection['test_indices'].values() for i in ids]

def format_question(r):
    assert len(r['choices'])==4
    return r['question'].strip()+'\n'+'\n'.join(f'{letter}. {choice}' for letter,choice in zip('ABCD',r['choices']))+'\nAnswer:'

with (pkg/'formal.jsonl').open('w') as f:
    for r in original:
        idx=r['source_index']; s=r['stratum']; target=tests[idx]; ids=selection['dev_indices'][s]
        assert len(ids)==5 and ids==[i for i,v in enumerate(dev) if v['subject']==s]
        assert (s,r['question'],r['options'])==(target['subject'],target['question'],target['choices'])
        assert r['identity']==f"cais/mmlu@{selection['revision']}:test:{idx}"
        parts=['The following are multiple choice questions (with answers) about '+s.replace('_',' ')+'.']
        parts.extend(format_question(dev[i])+' '+'ABCD'[dev[i]['answer']] for i in ids)
        parts.append(format_question(target))
        f.write(json.dumps(dict(identity=r['identity'],source_index=idx,subject=s,dev_indices=ids,prompt='\n\n'.join(parts)),ensure_ascii=False)+'\n')
remote='/jindofs_temp/users/557030/tflt/l32m5dual01'
config=json.loads((old/'package/config.json').read_text())
other=json.loads((root.parent/'gate_e_1216_19/package/config.json').read_text())
assert {c['group_id']:c for c in other['cells']}=={c['group_id']:c for c in config['cells']}
k3=json.loads((root.parent/'gate_e_1519_k3_ppu/package/config.json').read_text())['cells'][0]
assert k3==dict(group_id='Loop_K3',policy='loop',k=3)
cells=[config['cells'][0],config['cells'][2],k3]+config['cells'][3:]
assert [c['group_id'] for c in cells[:3]]==['Native','Loop_K2','Loop_K3'] and len({c['group_id'] for c in cells})==19
config.pop('window');config.update(windows=[[15,19],[12,16]],cells=cells,root=remote,output=remote+'/output',shots=5,target_count=428,logical_results=16264)
(pkg/'config.json').write_text(json.dumps(config,indent=2))
shutil.copytree(old/'package/runtime',pkg/'runtime',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','llama_worker.py'))
for name in ['bootstrap.py','setup_cu121.sh']:shutil.copyfile(old/'package'/name,pkg/name)
shutil.copyfile(root.parent/'gate_e_1519_k2_ppu_resume01/submit_once.py',root/'submit_once.py')
s=json.loads((old/'submission.json').read_text().replace('/ll32w1519g19a1/','/l32m5dual01/'));s.update(job_name='expr_m5_l32_2w_ll_'+datetime.datetime.now().strftime('%y%m%d%H%M%S'),quota_project='a100_agi_large_16',model_task_desc='Llama-3.2-3B-Instruct 标准 MMLU 428题同科5-shot候选似然，双窗[15,19)、[12,16)各测 Native、Loop K2/K3 和历史 SFA16，共16264条，合计8张A100。')
(root/'submission.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
