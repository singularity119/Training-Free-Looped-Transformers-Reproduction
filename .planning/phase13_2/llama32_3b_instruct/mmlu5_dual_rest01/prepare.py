import datetime
import hashlib
import json
from pathlib import Path
import shutil
import pyarrow.parquet as pq

d=Path(__file__).resolve().parent
previous=d.with_name('mmlu5_dual01')
selection=json.loads(Path('资产/报告/phase15_router/qwen35_w13_fivebench/mmlu_selection.json').read_text())
for filename, digest in selection['source_sha256'].items():
    assert hashlib.sha256((previous/'data'/filename).read_bytes()).hexdigest()==digest
tests=pq.read_table(previous/'data/test.parquet', columns=['subject','question','choices']).to_pylist()
dev=pq.read_table(previous/'data/dev.parquet').to_pylist()
old={r['source_index']:r for r in map(json.loads,(previous/'package/formal.jsonl').open())}
assert len(tests)==14042 and len(old)==428 and set(old)=={i for ids in selection['test_indices'].values() for i in ids}
pkg=d/'package'
shutil.copytree(previous/'package',pkg,ignore=shutil.ignore_patterns('formal.jsonl','__pycache__','*.pyc'))
def question(r):
    assert len(r['choices'])==4
    return r['question'].strip()+'\n'+'\n'.join(f'{letter}. {choice}' for letter,choice in zip('ABCD',r['choices']))+'\nAnswer:'
prefixes={}
for s,ids in selection['dev_indices'].items():
    assert len(ids)==5 and ids==[i for i,r in enumerate(dev) if r['subject']==s]
    sections=['The following are multiple choice questions (with answers) about '+s.replace('_',' ')+'.']
    sections.extend(question(dev[i])+' '+'ABCD'[dev[i]['answer']] for i in ids)
    prefixes[s]='\n\n'.join(sections)+'\n\n'
remaining=set()
with (pkg/'formal.jsonl').open('w') as f:
    for i,r in enumerate(tests):
        s=r['subject']
        row=dict(identity=f"cais/mmlu@{selection['revision']}:test:{i}",source_index=i,subject=s,
                 dev_indices=selection['dev_indices'][s],prompt=prefixes[s]+question(r))
        if i in old:
            assert row==old[i]
        else:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
            remaining.add(i)
assert len(remaining)==13614 and not (remaining & old.keys()) and len(remaining | old.keys())==14042
cfg=json.loads((pkg/'config.json').read_text().replace('l32m5dual01','l32m5rest01'))
cfg.update(target_count=len(remaining),logical_results=len(remaining)*len(cfg['cells'])*len(cfg['windows']))
assert cfg['logical_results']==517332
(pkg/'config.json').write_text(json.dumps(cfg,indent=2))
worker=pkg/'runtime/scripts/loopscope/llama_worker.py'
code=worker.read_text();assert code.count('==428')==1 and code.count('rows=428')==1
worker.write_text(code.replace("len(panel)==428","len(panel)==cfg['target_count']").replace('rows=428','rows=len(panel)'))
s=json.loads((previous/'submission.json').read_text().replace('l32m5dual01','l32m5rest01'));s.update(job_name='expr_m5r_l32_2w_ll_'+datetime.datetime.now().strftime('%y%m%d%H%M%S'),model_task_desc='Llama-3.2-3B-Instruct 标准 MMLU test 剩余13614题，排除5158944的428题，5-shot候选似然，双窗口各19组，共517332条，合计8张A100。')
(d/'submission.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
shutil.copyfile(previous/'submit_once.py',d/'submit_once.py')
(d/'check.py').write_text((previous/'check.py').read_text().replace("p/'data/tokenizer'","p.with_name('mmlu5_dual01')/'data/tokenizer'"))
print(cfg['target_count'],cfg['logical_results'])
