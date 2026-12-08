#!/usr/bin/env python3
"""Single-node GPQA18 launcher. Does not call a cloud submission API.

Inspect by default. --execute is for a separately authorized future container.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from tflt.loopscope.phase13_gpqa_retest import (
    assignments, cells, load_contract, load_rows, prepare_row, require, seal_group, write_json)


def interrupted(signum, frame):
    raise KeyboardInterrupt('launcher received ' + signal.Signals(signum).name)


def validate_config(config):
    require(config['gpu_type'] == 'A100-8x-640G' and config['train_node_num'] == 8
            and config['quota_project'] == 'a100_agi_large_16', 'fixed single-node eight-A100 allocation required')
    require(config['packing'] in (1, 2, 4, 6), 'unsupported explicit packing selection')
    require(config['mode'] in ('preflight', 'formal'), 'unknown mode')
    require(config['runtime_profile'] in ('cu121', 'cu128'), 'unknown runtime profile')
    active = config.get('active_gpu_indices', [0] if config['mode'] == 'preflight' else list(range(8)))
    require(active and len(active) == len(set(active)) and all(type(i) is int and 0 <= i < 8 for i in active),
            'active GPU indices outside allocated eight cards')
    if config['mode'] == 'preflight':
        require(config.get('wall_seconds', 1700) < 1800, 'preflight must stay under 30 minutes')
    if config['mode'] == 'formal':
        admission = config.get('formal_admission', 'verified_preflight')
        require(admission in ('verified_preflight', 'user_authorized_direct_full'),
                'unknown formal admission')
        if admission == 'user_authorized_direct_full':
            require(config['packing'] == 6 and active == list(range(8)),
                    'direct full authorization requires eight GPUs with six workers each')
            require(config.get('authorization_reference') and config.get('admission_reason'),
                    'direct full requires explicit user authorization reference and reason')
        else:
            require(config.get('preflight_evidence') and config.get('packing_evidence'),
                    'formal requires same-path preflight and representative packing evidence')
        require(config.get('max_new_tokens', 8192) == 8192, 'formal generation budget differs')
    for key in ('manifest', 'prompt_template', 'gpqa_pool', 'model_dir', 'output_dir',
                'attempt_id', 'source_commit'):
        require(bool(config.get(key)), 'missing config: '+key)


def launch(config, execute=False):
    validate_config(config)
    manifest = load_contract(config['manifest'], config['prompt_template'])
    model_source = config.get('model_source', 'exact_snapshot')
    require(model_source == manifest.get('model_source', 'exact_snapshot'),
            'launch model source differs from manifest')
    if model_source == 'existing_phase13_oss':
        require(config['model_dir'] == manifest['model_dir'], 'launch model path differs from manifest')
    raw_rows = load_rows(config['gpqa_pool'])
    if not execute:
        print(json.dumps(dict(status='INSPECT_ONLY', groups=list(cells(manifest)),
            wave1_pairs=len(assignments(raw_rows, manifest, 1)),
            wave2_pairs=len(assignments(raw_rows, manifest, 2)), config=config)))
        return
    from phase13_gpqa_retest_worker import verify_snapshot
    verify_snapshot(config['model_dir'], model_source)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['model_dir'], local_files_only=True)
    rows = [prepare_row(row, tokenizer) for row in raw_rows]
    root = Path(config['output_dir'])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'run_manifest.json', dict(contract=manifest, launch=config, target_gold_loaded=False))
    (root / 'inputs').mkdir()
    inputs = root / 'inputs' / 'panel.jsonl'
    with inputs.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    with (root / 'inputs' / 'prompt_template.txt').open('x', encoding='utf-8') as stream:
        stream.write(Path(config['prompt_template']).read_text())
    for group, cell in cells(manifest).items():
        write_json(root / 'groups' / group / 'config.json', cell)
    preflight = config['mode'] == 'preflight'
    selected = None
    if preflight:
        # All operator families, K3 included. Short generation proves functionality only.
        index = max(rows, key=lambda r: len(r['input_ids']))['source_index']
        families = ('Native', 'LoopK2', 'C2', 'A', 'B', 'B-MN', 'LoopK3', 'F3', 'K3_current_t_lambda0.5')
        selected = [{'source_index': index, 'group_id': g} for g in families]
    started = time.monotonic()
    results = []
    for wave in (1, 2):
        attempt = config['attempt_id'] + '-wave' + str(wave)
        pair_file = None
        if preflight:
            group_wave = {g['group_id']: g['wave'] for g in manifest['groups']}
            pairs = [p for p in selected if group_wave[p['group_id']] == wave]
            pair_file = root / 'attempts' / attempt / 'pairs.json'
            write_json(pair_file, pairs)
        else:
            pairs = None
        packing = config['packing']
        active = config.get('active_gpu_indices', [0] if preflight else list(range(8)))
        world = len(active) * packing
        children, logs = [], []
        deadline = started + config.get('wall_seconds', 1700 if preflight else 7*24*3600)
        try:
            for rank in range(world):
                if not assignments(rows, manifest, wave, world, rank, pairs):
                    continue
                command = [sys.executable, str(Path(__file__).with_name('phase13_gpqa_retest_worker.py')),
                    '--execute', '--manifest', config['manifest'], '--prompt-template', config['prompt_template'],
                    '--inputs', str(inputs), '--model-dir', config['model_dir'], '--output-dir', str(root),
                    '--wave', str(wave), '--rank', str(rank), '--world-size', str(world),
                    '--packing', str(packing), '--attempt-id', attempt, '--mode', config['mode'],
                    '--runtime-profile', config['runtime_profile'], '--source-commit', config['source_commit'],
                    '--model-source', model_source,
                    '--max-new-tokens', str(config.get('max_new_tokens', 64 if preflight else 8192))]
                if pair_file:
                    command += ['--pairs', str(pair_file)]
                log_path = root / 'attempts' / attempt / ('worker-%d.log' % rank)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log = log_path.open('x')
                logs.append(log)
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(active[rank // packing]))))
            while any(child.poll() is None for child in children):
                require(time.monotonic() < deadline, 'launcher wall limit exceeded')
                require(all(child.poll() in (None, 0) for child in children), 'worker failed; preserve partial output')
                time.sleep(1)
            require(all(child.returncode == 0 for child in children), 'worker failed')
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            for log in logs:
                log.close()
        if not preflight:
            for group in (g['group_id'] for g in manifest['groups'] if g['wave'] == wave):
                result = seal_group(root, group, rows, [attempt])
                require(result['valid'] == 448, 'wave incomplete: '+group)
                environments = sorted((root / 'groups' / group / 'attempts' / attempt).glob('workers/*/runtime.json'))
                write_json(root / 'groups' / group / 'environment.json', {
                    'runtime_profile': config['runtime_profile'],
                    'worker_environment_files': [str(path) for path in environments]})
                results.append(result)
            # Wave 2 starts only after all six first-wave groups have closed.
            write_json(root / ('wave%d_complete.json' % wave), dict(groups=results.copy(), target_gold_loaded=False))
    write_json(root / 'global_coverage.json', dict(mode=config['mode'], groups=results,
        status='PREFLIGHT_FUNCTIONAL_ONLY' if preflight else 'RAW_COMPLETE_8064',
        elapsed_seconds=time.monotonic()-started, allocated_gpu_hours=8*(time.monotonic()-started)/3600,
        target_gold_loaded=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    launch(json.loads(args.config.read_text()), args.execute)


if __name__ == '__main__':
    main()
