#!/usr/bin/env python3
"""Gate I two-node leader launcher; no cloud submission or scoring."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from phase13_multinode_start import node_binding
from tflt.loopscope.phase13_gpqa_retest import assignments, require, write_json


def validate_config(config):
    require((config['gpu_type'], config['train_node_num'], config['quota_project']) ==
            ('A100-8x-640G', 16, 'a100_agi_large_32'), 'fixed 16-A100 quota32 required')
    require(config['packing'] in (1, 2, 3, 4, 6), 'unsupported packing')
    require(config['mode'] in ('preflight', 'formal'), 'unknown mode')
    require(config['runtime_profile'] == 'cu121', 'frozen cu121 runtime required')
    require(config['model_source'] == 'existing_phase13_oss', 'frozen OSS model required')
    require(0 < config['wall_seconds'], 'positive deadline required')
    require(0 < config.get('max_new_tokens', 8192) <= 8192, 'invalid generation budget')
    if config['mode'] == 'preflight':
        require(config['wall_seconds'] < 1800, 'preflight must be below 30 minutes')
        require(config.get('pairs'), 'preflight requires explicit pairs')
    else:
        require(config.get('max_new_tokens', 8192) == 8192, 'formal budget must be 8192')
        require(config.get('preflight_evidence'), 'formal requires preflight evidence')
    for key in ('panel', 'manifest', 'model_dir', 'output_dir', 'attempt_id', 'source_commit'):
        require(bool(config.get(key)), 'missing config: '+key)


def worker_bindings(node, packing):
    require(node in (0, 1), 'invalid node')
    return [(node*8*packing+j, 16*packing, j//packing) for j in range(8*packing)]


def stop_children(children):
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def launch(config, execute=False, environment=None):
    validate_config(config)
    environment = dict(os.environ if environment is None else environment)
    node, leader = node_binding(environment)
    if not leader:
        return
    manifest = json.loads(Path(config['manifest']).read_text())
    with Path(config['panel']).open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        require(not ({'answer', 'answer_index', 'gold', 'target'} & row.keys()), 'gold field in panel')
    pairs = config.get('pairs')
    if isinstance(pairs, str):
        pairs = json.loads(Path(pairs).read_text())
    group_waves = {g['group_id']: g['wave'] for g in manifest['groups']}
    require(len(group_waves) == 18, '18 groups required')
    if pairs is not None:
        require(all(p['group_id'] in group_waves for p in pairs), 'unknown pair group')
    waves = {}
    for wave in (1, 2):
        selected = None if pairs is None else [p for p in pairs if group_waves[p['group_id']] == wave]
        waves[wave] = selected
    plan = []
    for wave, selected in waves.items():
        if selected == []:
            continue
        for rank, world, gpu in worker_bindings(node, config['packing']):
            work = assignments(rows, manifest, wave, world, rank, selected)
            if work:
                plan.append(dict(wave=wave, rank=rank, world=world, gpu=gpu, assigned=len(work)))
    require(plan, 'node has no work; preflight must exercise both nodes')
    if not execute:
        print(json.dumps(dict(status='INSPECT_ONLY', node=node, workers=plan,
                              assigned=sum(p['assigned'] for p in plan))))
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['model_dir'], local_files_only=True)
    for row in rows:
        require(tokenizer.encode(row['prompt'], add_special_tokens=False) == row['input_ids'],
                'frozen Gate C prompt/token IDs differ')
        require(len(row['input_ids']) + 8192 <= tokenizer.model_max_length,
                'untruncated context overflow')
    root = Path(config['output_dir'])
    # One writer creates shared ancestors; workers only create private children.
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
    node_root = root / ('node-'+str(node))
    node_root.mkdir(parents=True, exist_ok=False)
    inputs = node_root / 'panel.jsonl'
    with inputs.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    started = time.monotonic()
    deadline = started + config['wall_seconds']
    metadata = dict(node_index=node, hostname=os.uname().nodename,
        platform_environment={k: environment.get(k) for k in
            ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'CUDA_VISIBLE_DEVICES')},
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        assigned=sum(p['assigned'] for p in plan), workers=plan, launch=config,
        target_gold_loaded=False)
    write_json(node_root / 'startup.json', metadata)
    previous = {}
    def interrupted(signum, frame):
        raise KeyboardInterrupt('launcher received '+signal.Signals(signum).name)
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, interrupted)
    children, logs = [], []
    try:
        for wave, selected in waves.items():
            wave_plan = [p for p in plan if p['wave'] == wave]
            if not wave_plan:
                continue
            attempt = config['attempt_id']+'-wave'+str(wave)
            pair_file = None
            if selected is not None:
                pair_file = node_root / ('pairs-wave'+str(wave)+'.json')
                write_json(pair_file, selected)
            children, logs = [], []
            for item in wave_plan:
                command = [sys.executable, str(Path(__file__).with_name('phase13_mmlupro_worker.py')),
                    '--execute', '--manifest', config['manifest'], '--inputs', str(inputs),
                    '--model-dir', config['model_dir'], '--output-dir', str(root),
                    '--wave', str(wave), '--rank', str(item['rank']), '--world-size', str(item['world']),
                    '--packing', str(config['packing']), '--attempt-id', attempt,
                    '--mode', config['mode'], '--runtime-profile', config['runtime_profile'],
                    '--source-commit', config['source_commit'], '--model-source', config['model_source'],
                    '--max-new-tokens', str(config.get('max_new_tokens', 8192))]
                if pair_file:
                    command += ['--pairs', str(pair_file)]
                log = (node_root / ('wave%d-worker%d.log' % (wave, item['rank']))).open('x')
                logs.append(log)
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(environment, CUDA_VISIBLE_DEVICES=str(item['gpu']),
                             MMLUPRO_NODE_INDEX=str(node))))
            while any(child.poll() is None for child in children):
                require(time.monotonic() < deadline, 'launcher wall limit exceeded')
                require(all(child.poll() in (None, 0) for child in children), 'worker failed')
                time.sleep(1)
            require(all(child.returncode == 0 for child in children), 'worker failed')
            for log in logs:
                log.close()
            logs = []
            write_json(node_root / ('wave%d_complete.json' % wave), dict(
                assigned=sum(p['assigned'] for p in wave_plan), node_index=node,
                elapsed_seconds=time.monotonic()-started, target_gold_loaded=False))
        write_json(node_root / 'complete.json', dict(metadata,
            status='NODE_WORKERS_COMPLETE_COVERAGE_NOT_YET_VERIFIED',
            elapsed_seconds=time.monotonic()-started,
            completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    except BaseException as exc:
        write_json(node_root / 'failure.json', dict(node_index=node,
            exception=type(exc).__name__, reason=str(exc), elapsed_seconds=time.monotonic()-started))
        raise
    finally:
        stop_children(children)
        for log in logs:
            log.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    launch(json.loads(args.config.read_text()), args.execute)


if __name__ == '__main__':
    main()
