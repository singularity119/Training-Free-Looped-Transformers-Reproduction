#!/usr/bin/env python3
"""Deferred cloud entry: mounted source tree, isolated interpreter, bounded preflight.

Source is staged as regular files, so Python3.10 needs no tar filter support.
This script never submits a job. It runs only inside a separately authorized job.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import platform
import shutil
import tempfile


def interrupted(signum, frame):
    raise KeyboardInterrupt('bootstrap received ' + signal.Signals(signum).name)


def is_coordinator(config):
    if config['train_node_num'] != 16 or config['quota_project'] != 'a100_agi_large_32':
        raise ValueError('fixed sixteen-card quota32 allocation required')
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    if (int(os.environ['WORLD_SIZE']) != 16 or int(os.environ['LOCAL_WORLD_SIZE']) != 8
            or local != rank % 8 or not 0 <= rank < 16):
        raise ValueError('expected two eight-GPU nodes')
    return local == 0


def stage_runtime(source):
    """Reuse the successful launcher: node-local source, no shared bytecode cache."""
    local = Path(tempfile.mkdtemp(prefix='mmlupro18-source-')) / 'runtime'
    shutil.copytree(source, local, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    return local


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    config = json.loads(args.config.read_text())
    if not args.execute:
        print(json.dumps({'status': 'INSPECT_ONLY', 'config': config}))
        return
    if not is_coordinator(config):
        print(json.dumps({'status': 'NON_COORDINATOR_EXIT',
                          'local_rank': int(os.environ['LOCAL_RANK'])}), flush=True)
        return
    started = time.monotonic()
    wall = config.get('wall_seconds', 1700 if config['mode'] == 'preflight' else 7*24*3600)
    if config['mode'] == 'preflight' and wall >= 1800:
        raise ValueError('preflight including setup must be less than 30 minutes')
    deadline = started + wall
    source = Path(config['code_root'])
    node = int(os.environ['RANK']) // 8
    evidence = Path(config['bootstrap_evidence_dir']) / ('node-%d' % node)
    # Only node0 creates the shared bootstrap ancestor on Jindo.
    if node == 0:
        evidence.parent.mkdir(parents=True, exist_ok=False)
    else:
        parent_deadline = time.monotonic() + 120
        while not evidence.parent.is_dir():
            if time.monotonic() >= parent_deadline:
                raise TimeoutError('bootstrap shared parent not visible')
            time.sleep(0.5)
    evidence.mkdir(parents=False, exist_ok=False)
    def record(name, value):
        with (evidence / name).open('x') as stream:
            json.dump(value, stream, indent=2)
    base_python = sys.executable if config['base_python'] == 'bootstrap_interpreter' else config['base_python']
    record('startup.json', dict(python=sys.version, executable=sys.executable,
        platform=platform.platform(), hostname=platform.node(), source=str(source),
        model_dir=config['model_dir'], model_mounted=Path(config['model_dir']).is_dir(),
        active_gpu_indices=config['active_gpu_indices'], packing=config['packing'],
        target_gold_loaded=False, launcher_environment={key: os.environ.get(key) for key in
            ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'CUDA_VISIBLE_DEVICES')}))
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version',
        '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
    record('allocated_devices.json', dict(exit_code=gpu.returncode, devices=gpu.stdout, error=gpu.stderr))
    mounted_source = source
    source = stage_runtime(mounted_source)
    record('source_staging.json', dict(mounted_source=str(mounted_source), local_source=str(source),
        bytecode_cache_writes=False, target_gold_loaded=False))
    runtime_python = Path(config['runtime_dir']) / 'bin/python'
    commands = []
    if not runtime_python.exists():
        commands.append(['bash', config['setup_script'], base_python, config['runtime_dir']])
    commands.append([str(runtime_python), str(source / 'scripts/loopscope/phase13_mmlupro_start.py'),
                     '--config', str(args.config), '--execute'])
    env = dict(os.environ, PYTHONPATH=str(source / 'src'), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for sequence, command in enumerate(commands):
        log = (evidence / ('command-%d.log' % sequence)).open('x')
        child = subprocess.Popen(command, env=env, start_new_session=True,
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=max(0.1, deadline-time.monotonic()))
            if code:
                raise subprocess.CalledProcessError(code, command)
            record('command-%d-complete.json' % sequence, dict(command=command, exit_code=code))
            if command[0] == 'bash':
                for name in ('environment.json', 'installed_requirements.txt'):
                    shutil.copyfile(Path(config['runtime_dir']) / name, evidence / name)
        except BaseException as exc:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            record('failure.json', dict(exception=type(exc).__name__, reason=str(exc),
                command=command, exit_code=child.returncode, elapsed_seconds=time.monotonic()-started))
            raise
        finally:
            log.close()
    record('complete.json', dict(elapsed_seconds=time.monotonic()-started, target_gold_loaded=False))


if __name__ == '__main__':
    main()

