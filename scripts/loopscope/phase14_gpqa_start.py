#!/usr/bin/env python3
"""One checkpoint, eight A100s: synthetic preflight followed by Main448."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_config(config):
    require(config['group'] in ('CE', 'SP', 'FROB'), 'unknown checkpoint group')
    require(config['gpu_type'] == 'A100-8x-640G' and config['train_node_num'] == 8
            and config['quota_project'] == 'a100_agi_large_32', 'eight A100 resource identity differs')
    require(config.get('packing_cap', 4) in (1, 2, 3, 4), 'packing cap must be within 1..4')
    require(config.get('max_new_tokens', 8192) == 8192, 'frozen generation budget differs')
    for key in ('model_dir', 'checkpoint_dir', 'gpqa_pool', 'output_dir', 'attempt_id', 'source_commit'):
        require(bool(config.get(key)), 'missing config: ' + key)


def run_children(commands, log_paths, gpu_indices, deadline):
    children, logs = [], []
    try:
        for command, path, gpu in zip(commands, log_paths, gpu_indices):
            path.parent.mkdir(parents=True, exist_ok=True)
            log = path.open('x')
            logs.append(log)
            children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
        while any(child.poll() is None for child in children):
            require(time.monotonic() < deadline, 'launcher wall limit exceeded')
            require(all(child.poll() in (None, 0) for child in children),
                    'worker failed; preserve partial output')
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


def launch(config, execute=False):
    validate_config(config)
    if not execute:
        print(json.dumps(dict(status='INSPECT_ONLY', group=config['group'], gpu_count=8,
                              packing='MEASURED_AFTER_PREFLIGHT', target_gold_loaded=False)))
        return
    from tflt.loopscope.phase14_gpqa import load_pool, prepare_row, write_json, seal_group
    from transformers import AutoTokenizer
    import torch
    require(torch.cuda.device_count() == 8, 'coordinator must see eight GPUs')
    require(all('A100' in torch.cuda.get_device_name(i).upper() for i in range(8)),
            'allocated GPU is not A100')
    root = Path(config['output_dir'])
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + config.get('wall_seconds', 7 * 86400)
    try:
        tokenizer = AutoTokenizer.from_pretrained(config['model_dir'], local_files_only=True)
        rows = [prepare_row(row, tokenizer) for row in load_pool(config['gpqa_pool'])]
        require(len(rows) == 448 and len({row['identity'] for row in rows}) == 448,
                'expected 448 unique inputs')
        inputs = root / 'inputs' / 'panel.jsonl'
        inputs.parent.mkdir()
        with inputs.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        write_json(root / 'run_manifest.json', dict(launch=config, expected=448,
            input_tokens_min=min(len(r['input_ids']) for r in rows),
            input_tokens_max=max(len(r['input_ids']) for r in rows), target_gold_loaded=False))
        def command(mode, attempt, rank, world):
            return [sys.executable, str(Path(__file__).with_name('phase14_gpqa_worker.py')),
                '--execute', '--model-dir', config['model_dir'], '--checkpoint-dir', config['checkpoint_dir'],
                '--inputs', str(inputs), '--group', config['group'], '--output-dir', str(root),
                '--attempt-id', attempt, '--rank', str(rank), '--world-size', str(world), '--mode', mode]
        preflight_attempt = config['attempt_id'] + '-preflight'
        run_children([command('preflight', preflight_attempt, 0, 1)],
                     [root / 'attempts' / preflight_attempt / 'worker-0.log'], [0],
                     min(deadline, time.monotonic() + config.get('preflight_wall_seconds', 1700)))
        probe_path = (root / 'groups' / config['group'] / 'attempts' / preflight_attempt /
                      'workers' / '0' / 'preflight.json')
        probe = json.loads(probe_path.read_text())
        if config.get('preflight_only'):
            write_json(root / 'diagnostic_complete.json', probe)
            return
        require(probe['status'] == 'OK' and probe['oom_count'] == 0
                and probe['full_kv_tokens'] >= max(len(r['input_ids']) for r in rows) + 8192,
                'full-length memory probe did not close')
        gib = 1024 ** 3
        per_worker = probe['peak_reserved_bytes'] + probe['cuda_context_bytes'] + gib
        packing = min(config.get('packing_cap', 4),
                      int((probe['total_memory_bytes'] - 8 * gib) // per_worker))
        require(packing >= 1, 'single worker lacks measured memory headroom')
        world = 8 * packing
        write_json(root / 'preflight_admission.json', dict(status='PREFLIGHT_PASSED',
            attempt=preflight_attempt, packing=packing, world_size=world,
            scope='MODEL_CACHE_GENERATION_WRITE_AND_FULL_LENGTH_MEMORY',
            packing_measurement='SYNTHETIC_MAX_INPUT_PREFILL_AND_FULL_KV_DECODE',
            measured_peak_reserved_bytes=probe['peak_reserved_bytes'],
            cuda_context_bytes=probe['cuda_context_bytes'], per_worker_budget_bytes=per_worker,
            node_headroom_bytes=8*gib, target_gold_loaded=False))
        attempt = config['attempt_id']
        run_children([command('formal', attempt, rank, world) for rank in range(world)],
                     [root / 'attempts' / attempt / ('worker-%d.log' % rank) for rank in range(world)],
                     [rank // packing for rank in range(world)], deadline)
        coverage, extracted = seal_group(root, config['group'], rows, [attempt])
        write_json(root / 'coverage.json', coverage)
        require(coverage['valid'] == 448 and coverage['complete'], 'formal coverage incomplete')
        write_json(root / 'extraction_sealed.json', dict(group=config['group'], records=extracted,
            parser='STRICT_LAST_NONEMPTY_LINE_FINAL_ANSWER', target_gold_loaded=False))
        write_json(root / 'global_coverage.json', dict(status='RAW_COMPLETE_448', group=config['group'],
            coverage=coverage, elapsed_seconds=time.monotonic() - started,
            allocated_gpu_hours=8 * (time.monotonic() - started) / 3600,
            target_gold_loaded=False))
        if config.get('score_panel'):
            score_command = [sys.executable, str(Path(__file__).with_name('phase14_gpqa_score.py'))]
            for key, value in config['score_panel'].items():
                score_command.extend(['--'+key.replace('_', '-'), value])
            with (root / 'scoring.log').open('x') as score_log:
                subprocess.run(score_command, stdout=score_log, stderr=subprocess.STDOUT,
                               timeout=1800, check=True)
    except BaseException as exc:
        write_json(root / 'launcher_failure.json', dict(exception=type(exc).__name__, reason=str(exc),
            elapsed_seconds=time.monotonic() - started, target_gold_loaded=False))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt('launcher interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    launch(json.loads(args.config.read_text()), args.execute)


if __name__ == '__main__':
    main()
