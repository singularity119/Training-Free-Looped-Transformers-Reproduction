#!/usr/bin/env python3
"""Run one Phase14 GPQA task inside the official Lingjing NVIDIA image."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def is_coordinator(config):
    if int(os.environ.get('LOCAL_RANK', '0')) != 0:
        return False
    if (config['train_node_num'] != 8 or int(os.environ.get('RANK', '0')) != 0
            or int(os.environ.get('WORLD_SIZE', '1')) != 8
            or int(os.environ.get('LOCAL_WORLD_SIZE', '8')) != 8):
        raise ValueError('Expected one node with eight platform ranks')
    return True


def interrupted(signum, frame):
    raise KeyboardInterrupt('bootstrap interrupted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if not args.execute:
        print(json.dumps({'status': 'INSPECT_ONLY', 'group': config['group']}))
        return
    if not is_coordinator(config):
        print(json.dumps({'status': 'NON_COORDINATOR_EXIT'}), flush=True)
        return
    signal.signal(signal.SIGTERM, interrupted)
    began = time.monotonic()
    deadline = began + config.get('wall_seconds', 7 * 86400)
    evidence = Path(config['bootstrap_evidence_dir'])
    evidence.mkdir(parents=True, exist_ok=False)
    source = Path(tempfile.mkdtemp(prefix='phase14-gpqa-source-')) / 'runtime'
    shutil.copytree(config['code_root'], source,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    write_json(evidence / 'startup.json', dict(group=config['group'], python=sys.version,
        executable=sys.executable, hostname=platform.node(), mounted_source=config['code_root'],
        staged_source=str(source), target_gold_loaded=False,
        launcher_environment={key: os.environ.get(key) for key in
            ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'CUDA_VISIBLE_DEVICES')}))
    device = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version',
        '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
    write_json(evidence / 'allocated_devices.json', dict(exit_code=device.returncode,
        devices=device.stdout, error=device.stderr))
    if device.returncode:
        raise RuntimeError('nvidia-smi failed')
    env = dict(os.environ, PYTHONPATH=str(source / 'src'), PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1')
    runtime = Path(config.get('runtime_dir', tempfile.mkdtemp(prefix='phase14-gpqa-venv-')))
    python = runtime / 'bin/python'
    base_python = config.get('base_python', sys.executable)
    if base_python == 'bootstrap_interpreter':
        base_python = sys.executable
    probe = ('import json,torch; print(json.dumps(dict(torch=torch.__version__,'
             'cuda=torch.version.cuda,torch_file=torch.__file__)))')
    baseline = json.loads(subprocess.check_output([base_python, '-c', probe], env=env, text=True))
    write_json(evidence / 'vendor_torch.json', baseline)
    # Constrain the vendor CUDA stack while installing only the model API dependencies.
    constraints = source.parent / 'vendor-constraints.txt'
    constraints.write_text('torch==' + baseline['torch'] + '\n')
    commands = []
    if not python.exists():
        commands.extend([[base_python, '-m', 'venv', '--system-site-packages', str(runtime)],
            [str(python), '-m', 'pip', 'install', '--constraint', str(constraints),
             'transformers==4.57.1']])
    commands.append([str(python), '-c',
        "import json,torch,transformers; from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM; "
        "assert transformers.__version__=='4.57.1'; "
        "assert (torch.__version__,torch.version.cuda,torch.__file__)==" +
        repr((baseline['torch'], baseline['cuda'], baseline['torch_file']))])
    commands.append([str(python), str(source / 'scripts/loopscope/phase14_gpqa_start.py'),
                     '--config', str(args.config), '--execute'])
    try:
        for index, command in enumerate(commands):
            with (evidence / ('command-%d.log' % index)).open('x') as log:
                child = subprocess.Popen(command, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = child.wait(timeout=max(.1, deadline - time.monotonic()))
                    if code:
                        raise RuntimeError('bootstrap child %d exited %d' % (index, code))
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
            write_json(evidence / ('command-%d-complete.json' % index),
                       dict(exit_code=code, elapsed_seconds=time.monotonic() - began))
        write_json(evidence / 'complete.json', dict(elapsed_seconds=time.monotonic() - began,
                                                    target_gold_loaded=False))
    except BaseException as exc:
        write_json(evidence / 'failure.json', dict(exception=type(exc).__name__,
            reason=str(exc), elapsed_seconds=time.monotonic() - began))
        raise


if __name__ == '__main__':
    main()
