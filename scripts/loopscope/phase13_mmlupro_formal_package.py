#!/usr/bin/env python3
"""Stage unchanged successful runtime for missing-pair formal acquisition."""
import datetime
import json
from pathlib import Path
import shutil


def write(path, data):
    with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2)


def main():
    repo=Path(__file__).resolve().parents[2]
    base=repo/'.planning/phase13/mmlupro10_20261110'
    previous=base/'preflight1_20261110T021500'
    proof=json.loads((previous/'verification.json').read_text())
    assert proof['count']==128 and proof['oom_count']==0
    assert proof['max_prompt_tokens']==proof['tested_max_prompt_tokens']
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
    run_id='formal1_'+stamp
    root=base/run_id;root.mkdir()
    package=root/'package';shutil.copytree(previous/'package',package)
    cloud='/jindofs_temp/users/557030/tflt/phase13/mmlupro10_20261110/'+run_id
    old_cloud=json.loads((package/'runtime_config.json').read_text())['output_dir'].removesuffix('/output')
    config=json.loads((package/'runtime_config.json').read_text())
    for key,value in config.items():
        if isinstance(value,str):config[key]=value.replace(old_cloud,cloud)
    # Upper-bound a full additional8192 BF16 KV slots, even though peak already includes KV.
    extra_kv=8192*36*8*128*2*2
    per_worker=proof['max_peak_reserved_bytes']+extra_kv+1024**3
    packing=6
    assert packing*per_worker < proof['gpu_memory_bytes']*.85
    memory=dict(measured_packing=4, selected_packing=packing,
        measured_max_reserved_bytes=proof['max_peak_reserved_bytes'],
        extra_full_8192_kv_bytes=extra_kv, transient_allowance_per_worker_bytes=1024**3,
        estimated_six_worker_bytes=packing*per_worker, gpu_memory_bytes=proof['gpu_memory_bytes'],
        note='Six-worker throughput not yet measured; selected from new five-shot peak evidence plus conservative full-budget KV and transient allowance. Same independent batch1 numerical path.')
    config.update(mode='formal',packing=packing,wall_seconds=7*24*3600,attempt_id='formal1',
        preflight_evidence=str(previous/'verification.json'),packing_evidence=memory,
        runtime_dir='/tmp/mmlupro-'+run_id+'-cu121')
    manifest=json.loads((package/'plan_manifest.json').read_text())
    manifest.update(status='AUTHORIZED_FORMAL',runtime_validated=True)
    rows=[json.loads(line) for line in (package/'panel.jsonl').open()]
    reuse=json.loads((previous/'valid_raw_mapping.json').read_text())
    used={(x['source_index'],x['group_id']) for x in reuse}
    pairs=[dict(source_index=r['source_index'],group_id=g['group_id'])
           for g in manifest['groups'] for r in rows if (r['source_index'],g['group_id']) not in used]
    assert len(pairs)==21526 and len(pairs)+len(used)==21654
    # These are freshly built package artifacts, not historical run files.
    for name,value in [('runtime_config.json',config),('plan_manifest.json',manifest),('pairs.json',pairs)]:
        (package/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    write(package/'preflight_evidence.json',proof)
    write(package/'packing_evidence.json',memory)
    write(root/'reuse_mapping.json',reuse)
    submit=json.loads((previous/'submission.json').read_text())
    submit.update(job_name='expr_mp_i4_d7_r_'+stamp,
        model_task_desc='MMLU-Pro各域10%共1203题、Qwen3-4B-Instruct-2507旧OSS模型18配置正式推理。16张A100双节点，每卡6独立batch1 worker；新5-shot预检128条已验证并保留，仅补21526条，greedy8192，输出raw/环境/覆盖，不读取test gold。',
        entry_file=cloud+'/bootstrap.py',training_start_params=' --config '+cloud+'/runtime_config.json --execute')
    write(root/'submission.json',submit)
    shutil.copyfile(previous/'submit_once.py',root/'submit_once.py')
    write(root/'deployment.json',dict(package=str(package),mount_root=cloud,
        oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),
        new_pairs=len(pairs),reused_pairs=len(used),packing_evidence=memory))
    print(root)


if __name__=='__main__':main()
