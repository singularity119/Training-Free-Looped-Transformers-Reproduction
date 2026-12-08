"""Verify retained raw records and build a missing-only mkdir-race repair."""
import collections
import datetime
import json
from pathlib import Path
import shutil
import sys

BASE=Path(__file__).resolve().parent
OLD=BASE/'formal1_20261110150825'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
rows={r['source_index']:r for r in map(json.loads,(OLD/'package/panel.jsonl').open())}
manifest=json.loads((OLD/'package/plan_manifest.json').read_text())
configs={g['group_id']:g for g in manifest['groups']}
expected={(r['source_index'],r['group_id']) for r in json.loads((OLD/'package/pairs.json').read_text())}
valid={};invalid=[]
for file in sorted((OLD/'readback/output').glob('groups/*/attempts/*/workers/*/records/*.jsonl')):
    try:
        r=json.loads(file.read_text());key=(r['source_index'],r['group_id']);target=rows[key[0]]
        assert key in expected and key not in valid
        for field in ('identity','source_index','question_id','category','user_message','prompt','answer_spec','benchmark','task','source_dataset_index'):
            assert r[field]==target[field],field
        assert r['input_token_ids']==target['input_ids']
        assert r['status']=='OK' and r['target_gold_loaded'] is False
        for field,value in configs[key[1]].items():assert r['config'][field]==value
        assert r['max_new_tokens']==8192 and r['model_seed']==manifest['model_seed']
        g=r['effective_generation_config']
        assert g['do_sample'] is False and g['num_beams']==1 and g['max_new_tokens']==8192
        assert g['eos_token_id']==[151645,151643] and g['pad_token_id']==151643
        tokens=r['generated_token_ids'];assert 0<len(tokens)<=8192 and len(tokens)==r['generated_token_count']
        assert r['last_token_id']==tokens[-1]
        assert (r['eos_reached'] and tokens[-1] in [151645,151643]) or (r['truncated'] and len(tokens)==8192)
        p=r['runtime_evidence'];k=configs[key[1]]['k']
        assert p['prefill_count']==1 and p['cache_growth_closed'] and p['decode_count']==len(tokens)-1
        assert p['calls_per_forward_per_layer']==(k+1 if k else 1)
        envpath=OLD/'readback/output/attempts'/file.parents[3].name/'workers'/str(r['global_worker_rank'])/'environment.json'
        e=json.loads(envpath.read_text())
        assert (e['torch'],e['cuda'],e['transformers'])==('2.3.1+cu121','12.1','4.51.3')
        assert e['model_revision']=='UNVERIFIED_OSS_COPY' and 'A100' in e['gpu']
        valid[key]=str(file.resolve())
    except (AssertionError,KeyError,ValueError,FileNotFoundError) as ex:
        invalid.append(dict(path=str(file),error=type(ex).__name__,reason=str(ex)))
save(OLD/'retained_verification.json',dict(valid=len(valid),invalid=invalid,groups=dict(collections.Counter(g for _,g in valid)),gold_loaded=False))
if '--verify-only' in sys.argv:
    save(OLD/'valid_raw_mapping.json',[dict(source_index=k[0],group_id=k[1],raw_path=v) for k,v in valid.items()])
    print('valid',len(valid),'invalid',len(invalid))
    sys.exit(0)
if '--exclude-surviving-node' in sys.argv:
    assert all('/formal1-wave2/' in x['path'] and int(Path(x['path']).parents[1].name)>=48 for x in invalid), 'invalid record outside live node'
else:
    assert not invalid, 'inspect invalid records before preparing retry'
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
root=BASE/('repair1_'+stamp);root.mkdir();pkg=root/'package'
shutil.copytree(OLD/'package',pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
oldcloud=json.loads((pkg/'runtime_config.json').read_text())['output_dir'].removesuffix('/output')
cloud='/jindofs_temp/users/557030/tflt/phase13/logiqa_bbh18_20261110/'+root.name
pairs=[p for p in json.loads((pkg/'pairs.json').read_text()) if (p['source_index'],p['group_id']) not in valid]
assert len(pairs)+len(valid)==9216
surviving=set()
if '--exclude-surviving-node' in sys.argv:
    sys.path.insert(0,str(OLD/'package/runtime/src'))
    from tflt.loopscope.phase13_gpqa_retest import assignments
    original_pairs=json.loads((OLD/'package/pairs.json').read_text())
    wave2=[p for p in original_pairs if configs[p['group_id']]['wave']==2]
    for rank in range(48,96):
        surviving.update((row['source_index'],g) for row,g in assignments(list(rows.values()),manifest,2,96,rank,wave2))
    pairs=[p for p in pairs if (p['source_index'],p['group_id']) not in surviving]
    assert len(pairs)==3072 and len(surviving)==3072
    save(root/'surviving_node_pairs.json',[dict(source_index=i,group_id=g) for i,g in sorted(surviving)])
save(pkg/'pairs.json',pairs)
config=json.loads((pkg/'runtime_config.json').read_text())
config={k:v.replace(oldcloud,cloud) if isinstance(v,str) else v for k,v in config.items()}
config.update(attempt_id='repair1',runtime_dir='/tmp/logiqa-bbh-repair1-'+stamp+'-cu121')
save(pkg/'runtime_config.json',config)
launcher=pkg/'runtime/scripts/loopscope/phase13_mmlupro_start.py'
text=launcher.read_text();needle="    node_root = root / ('node-'+str(node))"
insert='''    # One writer creates shared ancestors; workers only create private children.
    ready = root / 'shared_directories_ready.json'
    shared = [root / 'attempts' / (config['attempt_id']+'-wave'+str(w)) / 'workers' for w in (1, 2)]
    shared += [root / 'groups' / g / 'attempts' / (config['attempt_id']+'-wave'+str(w)) / 'workers'
               for g, w in group_waves.items()]
    if node == 0:
        for directory in shared:
            directory.mkdir(parents=True, exist_ok=True)
        write_json(ready, {'status': 'SHARED_ANCESTORS_CREATED', 'directories': len(shared)})
    else:
        wait_deadline = time.monotonic() + 600
        while not ready.is_file() or not all(d.is_dir() for d in shared):
            require(time.monotonic() < wait_deadline, 'shared directory initialization timed out')
            time.sleep(1)
'''
assert text.count(needle)==1
launcher.write_text(text.replace(needle,insert+needle))
submit=json.loads((OLD/'submission.json').read_text())
submit.update(job_name='expr_lb_i4_v1_r_'+stamp,model_task_desc=f'Qwen3-4B-Instruct-2507旧OSS模型LogiQA256+BBH256、18配置续跑：修复Jindo共享目录并发创建冲突，保留{len(valid)}条已验证输出，仅补{len(pairs)}条。16A100、每卡6独立batch1，BF16/greedy8192不变，fresh输出供v1封存评分。',entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute')
if surviving:
    submit['model_task_desc']+=' 用户允许临时总24卡；旧节点8卡继续其独立3072条，本次新16卡仅补失败节点3072条，互不重叠。'
save(root/'submission.json',submit);shutil.copyfile(OLD/'submit_once.py',root/'submit_once.py')
save(root/'reuse_mapping.json',[dict(source_index=k[0],group_id=k[1],raw_path=v) for k,v in valid.items()])
save(root/'deployment.json',dict(package=str(pkg),mount_root=cloud,oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),new_pairs=len(pairs),reused_pairs=len(valid)))
print(root)
print('retained',len(valid),'missing',len(pairs))
