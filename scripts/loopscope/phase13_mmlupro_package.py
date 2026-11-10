#!/usr/bin/env python3
"""Build a fresh Gate I preflight package from the successful formal4 runtime."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    base = repo / '.planning/phase13/mmlupro10_20261110'
    old = repo / '.planning/phase13/gpqa_retest_20261104/full/20261104T094719Z_r3'
    root = base / args.run_id
    root.mkdir(exist_ok=False)
    package = root / 'package'
    package.mkdir()
    shutil.copytree(old / 'package/runtime', package / 'runtime',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('phase13_mmlupro_start.py', 'phase13_mmlupro_worker.py', 'phase13_multinode_start.py'):
        shutil.copyfile(repo / 'scripts/loopscope' / name, package / 'runtime/scripts/loopscope' / name)
    shutil.copyfile(repo / 'scripts/loopscope/phase13_mmlupro_bootstrap.py', package / 'bootstrap.py')
    shutil.copyfile(old / 'package/setup_cu121.sh', package / 'setup_cu121.sh')
    panel_root = base / 'panel_20261110'
    shutil.copyfile(panel_root / 'panel.jsonl', package / 'panel.jsonl')
    shutil.copyfile(panel_root / 'sampling_manifest.json', package / 'sampling_manifest.json')
    rows = [json.loads(line) for line in (package / 'panel.jsonl').open()]
    manifest = json.loads((old / 'plan_manifest.json').read_text())
    for key in ('prompt_file', 'option_shuffle_seed', 'fallback_authorized', 'resource_proposal',
                'preflight_status', 'packing_status'):
        manifest.pop(key, None)
    manifest.update(executor='01a1c16f-eb6b-7c53-80a6-afa475e7ba74', executor_thinking='low',
        status='AUTHORIZED_PREFLIGHT', population=len(rows), total_pairs=18*len(rows),
        wave_pairs={'1':6*len(rows), '2':12*len(rows)},
        dataset='TIGER-Lab/MMLU-Pro', dataset_revision='b189ec765aa7ed75c8acfea42df31fdae71f97be',
        prompt_version='D7_native_5shot_CoT', option_order='original', sampling_seed=20261110,
        target_gold_loaded=False, runtime_validated=False)
    dump(package / 'plan_manifest.json', manifest)
    # Engineering subset only: never alters the frozen formal 1203-question panel.
    long_rows = sorted(rows, key=lambda r: (-len(r['user_message']), r['source_index']))
    pairs = []
    for wave in (1, 2):
        groups = [g['group_id'] for g in manifest['groups'] if g['wave'] == wave]
        for i, group in enumerate(groups):
            count = 64 // len(groups) + (i < 64 % len(groups))
            pairs.extend(dict(source_index=r['source_index'], group_id=group) for r in long_rows[:count])
    dump(package / 'pairs.json', pairs)
    cloud = '/jindofs_temp/users/557030/tflt/phase13/mmlupro10_20261110/' + args.run_id
    config = dict(mode='preflight', submission_authorized=True, gpu_type='A100-8x-640G',
        train_node_num=16, quota_project='a100_agi_large_32', active_gpu_indices=list(range(8)),
        packing=4, runtime_profile='cu121', wall_seconds=1740, max_new_tokens=8192,
        manifest=cloud+'/plan_manifest.json', panel=cloud+'/panel.jsonl', pairs=cloud+'/pairs.json',
        model_dir=manifest['model_dir'], model_source='existing_phase13_oss',
        output_dir=cloud+'/output', attempt_id='preflight1',
        source_commit='014cb577e387fde976bf9b649d066f3577686c9b + isolated Gate I scripts',
        code_root=cloud+'/runtime', base_python='bootstrap_interpreter',
        runtime_dir='/tmp/mmlupro-'+args.run_id+'-cu121', setup_script=cloud+'/setup_cu121.sh',
        bootstrap_evidence_dir=cloud+'/bootstrap')
    dump(package / 'runtime_config.json', config)
    submission = json.loads((old / 'submission.json').read_text())
    submission.update(job_name='expr_mp_i4_d7_r_20261110021500',
        model_task_desc='MMLU-Pro各域10%固定1203题、Qwen3-4B-Instruct-2507旧OSS模型18配置推理预检：16张A100双节点、每卡4独立worker、5-shot CoT greedy8192。以128个可保留长输入pair验证分片、加载、算子与显存；不读test gold，产出逐题raw和环境证据。',
        entry_file=cloud+'/bootstrap.py', training_start_params=' --config '+cloud+'/runtime_config.json --execute',
        train_node_num=16, quota_project='a100_agi_large_32')
    dump(root / 'submission.json', submission)
    shutil.copyfile(old / 'submit_once.py', root / 'submit_once.py')
    dump(root / 'deployment.json', dict(package=str(package), mount_root=cloud,
        oss_root='oss://sampool-bucket/deltalake/other_sample'+cloud.removeprefix('/jindofs_temp'),
        total_panel=len(rows), preflight_pairs=len(pairs), uploaded=False))
    dump(package / 'source_files.json', dict(
        inherited_runtime=str(old / 'package/runtime'),
        branch=subprocess.check_output(['git','-C',str(repo),'branch','--show-current'], text=True).strip(),
        files=[str(x.relative_to(package)) for x in sorted(package.rglob('*')) if x.is_file()],
        target_gold_loaded=False))
    print(root)


if __name__ == '__main__':
    main()
