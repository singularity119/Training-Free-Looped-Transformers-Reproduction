#!/usr/bin/env python3
"""Verify raw identity/runtime coverage without extracting answers or reading gold."""
import argparse
import collections
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    args = p.parse_args()
    root = args.run_root
    package = root / 'package'
    output = root / 'readback/output'
    manifest = json.loads((package / 'plan_manifest.json').read_text())
    rows = {r['source_index']:r for r in map(json.loads,(package/'panel.jsonl').open())}
    pairs = {(r['source_index'],r['group_id']) for r in json.loads((package/'pairs.json').read_text())}
    configs = {g['group_id']:g for g in manifest['groups']}
    actual, records = {}, []
    for file in sorted(output.glob('groups/*/attempts/*/workers/*/records/*.jsonl')):
        r = json.loads(file.read_text())
        key = r['source_index'], r['group_id']
        assert key in pairs and key not in actual, ('unexpected or duplicate',key)
        target = rows[r['source_index']]
        for field in ('identity','source_index','question_id','category','choices','choice_labels','user_message'):
            assert r[field] == target[field], (key,field)
        assert r['displayed_choice_indices'] == list(range(len(target['choices'])))
        assert r['status']=='OK' and r['target_gold_loaded'] is False
        for field,value in configs[r['group_id']].items():assert r['config'][field]==value
        assert r['max_new_tokens']==8192 and r['model_seed']==manifest['model_seed']
        gen = r['effective_generation_config']
        assert gen['do_sample'] is False and gen['num_beams']==1 and gen['max_new_tokens']==8192
        assert gen['eos_token_id']==[151645,151643] and gen['pad_token_id']==151643
        tokens=r['generated_token_ids'];assert 0<len(tokens)<=8192 and len(tokens)==r['generated_token_count']
        assert r['last_token_id']==tokens[-1]
        assert (r['eos_reached'] and tokens[-1] in [151645,151643]) or (r['truncated'] and len(tokens)==8192)
        proof=r['runtime_evidence']
        assert proof['prefill_count']==1 and proof['cache_growth_closed']
        assert proof['decode_count']==len(tokens)-1
        k=configs[r['group_id']]['k']
        # Frozen wrapper also calls the original layer once on the native path.
        assert proof['calls_per_forward_per_layer']==(k+1 if k is not None else 1)
        actual[key]=str(file.resolve())
        records.append({field:r[field] for field in ('group_id','generated_token_count',
            'elapsed_seconds','peak_allocated_bytes','peak_reserved_bytes','truncated')})
        records[-1]['input_token_count']=len(r['input_token_ids'])
    assert set(actual)==pairs, ('coverage',len(actual),len(pairs))
    envs=[json.loads(f.read_text()) for f in output.glob('attempts/*/workers/*/environment.json')]
    assert envs
    for e in envs:
        assert (e['torch'],e['cuda'],e['transformers'])==('2.3.1+cu121','12.1','4.51.3')
        assert e['model_revision']=='UNVERIFIED_OSS_COPY' and 'A100' in e['gpu']
    nodes=[json.loads((output/f'node-{n}/complete.json').read_text()) for n in (0,1)]
    assert len({n['hostname'] for n in nodes})==2
    for n in nodes:
        e=n['platform_environment'];assert e['WORLD_SIZE']=='16' and e['LOCAL_WORLD_SIZE']=='8'
        assert int(e['RANK'])==n['node_index']*8
    assert sum(n['assigned'] for n in nodes)==len(actual)
    complete=[json.loads(f.read_text()) for f in output.glob('attempts/*/workers/*/complete.json')]
    assert len(complete)==len(envs) and sum(c['completed'] for c in complete)==len(actual)
    assert not list(output.rglob('failure.json'))
    node_rows=[json.loads(line) for line in (output/'node-0/panel.jsonl').open()]
    other_rows=[json.loads(line) for line in (output/'node-1/panel.jsonl').open()]
    assert node_rows==other_rows
    summary=dict(status='RAW_IDENTITY_RUNTIME_CLOSED', count=len(actual),
        groups=dict(collections.Counter(r['group_id'] for r in records)),
        worker_environments=len(envs), nodes=[dict(node=n['node_index'],hostname=n['hostname'],
        elapsed_seconds=n['elapsed_seconds']) for n in nodes],
        max_prompt_tokens=max(len(r['input_ids']) for r in node_rows),
        tested_max_prompt_tokens=max(r['input_token_count'] for r in records),
        max_generated_tokens=max(r['generated_token_count'] for r in records),
        total_generated_tokens=sum(r['generated_token_count'] for r in records),
        total_worker_generation_seconds=sum(r['elapsed_seconds'] for r in records),
        max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records),
        max_peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in records),
        gpu_memory_bytes=min(e['total_memory_bytes'] for e in envs),
        truncated=sum(r['truncated'] for r in records), oom_count=0,
        target_gold_loaded=False, answer_extraction_performed=False)
    with (root/'verification.json').open('x') as f:json.dump(summary,f,indent=2)
    with (root/'valid_raw_mapping.json').open('x') as f:
        json.dump([dict(source_index=k[0],group_id=k[1],raw_path=v) for k,v in actual.items()],f,indent=2)
    print(json.dumps(summary))


if __name__=='__main__':main()
