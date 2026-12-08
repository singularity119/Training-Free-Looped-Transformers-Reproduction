"""Build Gate J from successful Gate I runtime and exact Gate C prompts."""
import collections
import datetime
import json
from pathlib import Path
import subprocess
import shutil

BASE = Path(__file__).resolve().parent
PREVIOUS = BASE.parent/'mmlupro10_20261110/formal1_20261110024825'
stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
ROOT = BASE/('formal1_'+stamp)
ROOT.mkdir()
PKG = ROOT/'package'
shutil.copytree(PREVIOUS/'package', PKG, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
old = json.loads((PKG/'runtime_config.json').read_text())['output_dir'].removesuffix('/output')
cloud = '/jindofs_temp/users/557030/tflt/phase13/logiqa_bbh18_20261110/'+ROOT.name
def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
sources = {}
for name in ('logiqa2','bbh'):
    uri = 'oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/inference/'+name+'.jsonl'
    raw = subprocess.check_output(['/Users/singularity/.local/bin/ossutil','cat',uri,'--quiet','--endpoint','oss-cn-zhangjiakou.aliyuncs.com'],timeout=60)
    (ROOT/(name+'_source.jsonl')).write_bytes(raw)
    for line in raw.decode().split('\n'):
        if line:
            row=json.loads(line)
            assert not {'gold','target','answer','correct','score'}.intersection(row)
            sources[row['identity']]=row
prepared=BASE.parent/'gate_c/full16_20261102T145828Z/shard0/readback/bootstrap/prepared_inputs.jsonl'
rows=[]
for line in prepared.open():
    p=json.loads(line)
    if p['stratum']=='gpqa_main': continue
    s=sources[p['identity']]
    assert p['prompt']=='<|im_start|>user\n'+s['user_message']+'<|im_end|>\n<|im_start|>assistant\n'
    row=dict(s,**p)
    row.update(source_dataset_index=s['source_index'],source_index=p['panel_index'],
               question_id=p['identity'],category=p['stratum'])
    rows.append(row)
assert len(rows)==len({r['identity'] for r in rows})==512
assert collections.Counter(r['stratum'] for r in rows)==dict(logiqa2=256,logical_deduction_five_objects=64,date_understanding=64,boolean_expressions=64,tracking_shuffled_objects_five_objects=64)
with (PKG/'panel.jsonl').open('w') as f:
    for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
manifest=json.loads((PKG/'plan_manifest.json').read_text())
for k in ('dataset_revision','sampling_seed'):manifest.pop(k,None)
manifest.update(executor='01a1c445-0574-7272-b4f3-9e44668659b1',population=512,total_pairs=9216,
    wave_pairs={'1':3072,'2':6144},dataset='Frozen Phase13 LogiQA256 and BBH4x64',
    prompt_version='unchanged Gate C prepared prompt and input_ids',executor_thinking='default')
pairs=[dict(source_index=r['source_index'],group_id=g['group_id']) for g in manifest['groups'] for r in rows]
assert len(pairs)==len({(p['source_index'],p['group_id']) for p in pairs})==9216
save(PKG/'plan_manifest.json',manifest);save(PKG/'pairs.json',pairs)
config=json.loads((PKG/'runtime_config.json').read_text())
config={k:v.replace(old,cloud) if isinstance(v,str) else v for k,v in config.items()}
config.update(runtime_dir='/tmp/logiqa-bbh-'+stamp+'-cu121',source_commit='014cb577e387fde976bf9b649d066f3577686c9b + Gate I runtime + Gate J input-only adapter',
    preflight_evidence=str(PREVIOUS/'verification.json'))
save(PKG/'runtime_config.json',config)
worker=PKG/'runtime/scripts/loopscope/phase13_mmlupro_worker.py'
text=worker.read_text()
start=text.index("        require(2 <= len(row['choices'])")
end=text.index('    pairs = ',start)
text=text[:start]+'''        require(all(key in row for key in ('question_id', 'category', 'user_message', 'prompt', 'input_ids', 'answer_spec')),
                'incomplete frozen LogiQA/BBH row')
'''+text[end:]
text=text.replace("schema='loopscope.mmlupro18.raw.v1'","schema='loopscope.logiqa_bbh18.raw.v1'")
text=text.replace("input_token_ids=row['input_ids'], choices=row['choices'], choice_labels=row['choice_labels'],\n                    displayed_choice_indices=row['displayed_choice_indices'], model_seed=manifest['model_seed'],", "input_token_ids=row['input_ids'], answer_spec=row['answer_spec'],\n                    benchmark=row['benchmark'], task=row['task'], source_dataset_index=row['source_dataset_index'],\n                    model_seed=manifest['model_seed'],")
worker.write_text(text)
launcher=PKG/'runtime/scripts/loopscope/phase13_mmlupro_start.py'
text=launcher.read_text()
start=text.index("        row['displayed_choice_indices']")
end=text.index('        require(len(row[',start)
text=text[:start]+'''        require(tokenizer.encode(row['prompt'], add_special_tokens=False) == row['input_ids'],
                'frozen Gate C prompt/token IDs differ')
'''+text[end:]
launcher.write_text(text)
submit=json.loads((PREVIOUS/'submission.json').read_text())
submit.update(job_name='expr_lb_i4_v1_r_'+stamp,model_task_desc='重测Qwen3-4B-Instruct-2507旧OSS模型：LogiQA256题与BBH固定四子任务各64题，18配置共9216条全新推理。16张A100、每卡6个独立batch1 worker，greedy/BF16/8192；输出原始生成与覆盖证据，供最终选择v1封存后统一评分。',entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute')
save(ROOT/'submission.json',submit)
shutil.copyfile(PREVIOUS/'submit_once.py',ROOT/'submit_once.py')
save(ROOT/'deployment.json',dict(package=str(PKG),mount_root=cloud,oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),new_pairs=9216,reused_pairs=0))
save(ROOT/'preparation.json',dict(executor=manifest['executor'],frozen_prompt_source=str(prepared),counts=dict(collections.Counter(r['stratum'] for r in rows)),pairs=9216,gold_loaded=False,resource_check='Same-day Gate I official image/spec verified. Current built-in browser unavailable (Statsig timeout); CLI service admission checks quota/permission. No live free-quota claim.',reuse_evidence=str(PREVIOUS/'verification.json'),adapter='Input validation and metadata only; retain exact old prompt/input_ids; no runtime/scientific changes'))
print(ROOT)
