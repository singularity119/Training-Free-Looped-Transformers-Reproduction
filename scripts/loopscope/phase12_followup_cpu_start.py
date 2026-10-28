#!/usr/bin/env python3
"""Lingjing CPU-only environment deployment and bounded scorer validation."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--scoring-root', type=Path, required=True)
    parser.add_argument('--vendor-root', type=Path, help='existing immutable archives/wheels; new runtime install remains fresh')
    args = parser.parse_args()
    root = args.root
    vendor = args.vendor_root or root / 'vendor'
    output = root / 'bootstrap'
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    deadline = started + 1740
    work = Path(tempfile.mkdtemp(prefix='phase12-cpu-validation-'))
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    commands = []

    def run(command, name):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('deployment_validation_deadline')
        with (output / name).open('x') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
            try:
                code = child.wait(timeout=remaining)
            except BaseException:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise
        commands.append({'argv': command, 'exit_code': code, 'log': str(output / name)})
        if code:
            raise RuntimeError(name + '_exit_' + str(code))

    try:
        if list(Path('/dev').glob('nvidia[0-9]*')) or os.environ.get('WORLD_SIZE', '1') != '1':
            raise RuntimeError('single_node_zero_gpu_required')
        payload = work / 'payload'
        payload.mkdir()
        with tarfile.open(root / 'payload.tar.gz') as archive:
            archive.extractall(payload, filter='data')
        prefixes = {}
        for benchmark in ('autologi', 'lcb'):
            directory = work / ('runtime-' + benchmark)
            directory.mkdir()
            with tarfile.open(vendor / ('python-' + benchmark + '.tar.gz')) as archive:
                archive.extractall(directory, filter='data')
            prefixes[benchmark] = directory / 'python'
        wheels = sorted(str(path) for path in vendor.glob('*.whl'))
        if len(wheels) != 2:
            raise RuntimeError('exact_two_dependency_wheels_required')
        run([str(prefixes['lcb'] / 'bin/python3'), '-m', 'pip', 'install', '--no-index',
             '--no-deps', *wheels], 'install_lcb.log')
        env['PYTHONPATH'] = str(payload / 'src')
        env['PHASE12_CPU_ORIGINAL_MOUNT_NS'] = os.readlink('/proc/self/ns/mnt')
        run(['unshare', '--mount', '--fork', '--kill-child=SIGKILL',
             str(prefixes['autologi'] / 'bin/python3'),
             str(payload / 'scripts/loopscope/phase12_followup_cpu_validate.py'),
             '--root', str(root), '--work', str(payload), '--scoring-root', str(args.scoring_root),
             '--python-autologi', str(prefixes['autologi']), '--python-lcb', str(prefixes['lcb']),
             '--timeout-seconds', str(max(120, int(deadline - time.monotonic()) - 10))], 'validation.log')
        write(output / 'commands.json', commands)
        write(output / 'complete.json', {'exit_code': 0, 'elapsed_seconds': time.monotonic() - started,
                                         'work_root': str(work), 'candidate_execution_owned_by_admitted_backend': True})
    except BaseException as error:
        write(output / 'commands.json', commands)
        write(output / 'failure.json', {'exit_code': 1, 'error_type': type(error).__name__,
                                        'reason': str(error), 'elapsed_seconds': time.monotonic() - started})
        raise


if __name__ == '__main__':
    main()
