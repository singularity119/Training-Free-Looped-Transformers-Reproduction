#!/usr/bin/env python3
"""After explicit user release, validate old gold-free commits and plan missing work."""
import argparse
import copy
import json
from pathlib import Path

from d14_contract import metadata, read, validate_bundle
from phase11_d14_launch import make_plan
from tflt.loopscope.phase11_d14 import CELLS, COUNT, validate_job, validate_pool
from tflt.loopscope.phase11_panel import require, write_json_once


def prepare(config, tokenizer, output):
    cloud = Path(config['cloud_root'])
    source = config['resume_source']
    old_root = Path(source['cloud_root'])
    release = read(cloud / 'resume-release.json')
    require(release.get('user_stop_notification_received') is True and
            release.get('source_task_id') == source['task_id'] and
            release.get('source_model_training_job_id') == source['model_training_job_id'] and
            release.get('confirmed_status') in ('STOPPED', 'CANCELLED') and
            release.get('source_commit') == source['source_commit'],
            'explicit user stop notification and independent terminal confirmation required')
    original = read(old_root / 'registry-formal.json')
    require(original['schema'] == 'loopscope.phase11.thinking2507.full_registry.v1',
            'old registry schema differs')
    pool = validate_pool(read(cloud / 'inputs/formal/thinking-pool.json'))
    reused, done, invalid = [], {key: set() for key in CELLS}, []
    for old_job in original['jobs']:
        cell = validate_job(old_job)
        require(old_job['source_commit'] == source['source_commit'] and
                not old_job['synthetic'] and not old_job['engineering'] and
                Path(old_job['run_root']).is_relative_to(old_root / 'runs/formal') and
                Path(old_job['pool']).is_relative_to(old_root / 'inputs/formal'),
                'old producer source/root/scope differs')
        old_pool = validate_pool(read(old_job['pool']))
        require(old_pool['rows'] == pool['rows'] and
                old_pool['test_identities'] == pool['test_identities'] and
                old_pool['thinking2507_model_provenance'] == pool['thinking2507_model_provenance'],
                'resume changes original model provenance, prompts, options, or input IDs')
        meta = metadata(old_job, cell, old_pool)
        old_run = Path(old_job['run_root'])
        if not old_run.exists():
            continue
        require(read(old_run / 'command_args.json') == meta, 'old worker command binding differs')
        indices = []
        for item in sorted((old_run / 'complete').glob('*.json')):
            require(item.stem.isdigit() and item.name == f'{int(item.stem):06d}.json',
                    'old complete filename differs')
            i = int(item.stem)
            require(i in old_job['indices'] and i not in done[old_job['cell_key']],
                    'duplicate or out-of-shard old complete record')
            try:
                bundle = read(item)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                invalid.append({'path': str(item), 'exception': type(exc).__name__,
                                'action': 'PRESERVE_OLD_AND_RECOMPUTE_MISSING'})
                continue
            # Content/identity/mechanism errors propagate; never hide scientific drift.
            validate_bundle(i, bundle['record'], bundle['telemetry'], meta, old_pool, tokenizer)
            done[old_job['cell_key']].add(i)
            indices.append(i)
        if indices:
            entry = copy.deepcopy(old_job)
            entry.update(indices=indices, reuse_source_job=copy.deepcopy(old_job))
            reused.append(entry)
    plan = make_plan(cloud / 'runs/formal', cloud / 'inputs/formal/thinking-pool.json',
                     config['source_commit'], config['total_cards'], False, config['packing'])
    missing = {key: sorted(set(range(COUNT)) - done[key]) for key in CELLS}
    new_jobs = []
    for task in plan['tasks']:
        jobs = []
        for job in task['jobs']:
            job['indices'] = missing[job['cell_key']][task['rank']::plan['logical_workers']]
            if job['indices']:
                validate_job(job)
                jobs.append(job)
                new_jobs.append(job)
        task['jobs'] = jobs
    registry = {'schema': original['schema'], 'jobs': reused + new_jobs,
        'resume_provenance': {'source_commit': source['source_commit'],
            'new_source_commit': config['source_commit'], 'source_registry': original,
            'old_root': str(old_root), 'new_root': str(cloud),
            'reuse_validation': 'TOKENIZER_VALIDATED_GOLD_FREE'}}
    pairs = [(job['cell_key'], i) for job in registry['jobs'] for i in job['indices']]
    require(len(pairs) == 1344 and set(pairs) == {(key, i) for key in CELLS for i in range(COUNT)},
            'reuse plus missing plan does not close exactly 1344 unique records')
    plan['registry'] = registry
    output.mkdir(parents=True, exist_ok=False)
    write_json_once(output / 'plan-formal.json', plan)
    write_json_once(output / 'registry-formal.json', registry)
    receipt = {'status': 'GOLD_FREE_RESUME_PLAN_READY', 'target_gold_loaded': False,
        'source_task_id': source['task_id'], 'source_commit': source['source_commit'],
        'new_source_commit': config['source_commit'], 'original_raw_modified': False,
        'reused_counts': {key: len(done[key]) for key in CELLS},
        'missing_counts': {key: len(missing[key]) for key in CELLS},
        'reused_records': sum(map(len, done.values())), 'new_records': sum(map(len, missing.values())),
        'total_records': 1344, 'packing': config['packing'],
        'logical_workers': plan['logical_workers'], 'invalid_serializations': invalid}
    write_json_once(output / 'resume-validation.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    print(json.dumps(prepare(read(args.config), tokenizer, args.output_dir)))
