#!/usr/bin/env python3
"""Fresh CPU deployment using B's fixed runtimes; probe before scoring."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import tempfile
import time


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    config = json.loads((root/'config.json').read_text())
    bootstrap = root/'bootstrap'
    bootstrap.mkdir(exist_ok=False)
    work = Path(tempfile.mkdtemp(prefix='phase12-subset-score-'))
    started = time.monotonic()
    commands = []
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(command, name):
        with (bootstrap/name).open('x') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
            try:
                code = child.wait(timeout=max(1,10800-(time.monotonic()-started)))
            except BaseException:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                raise
        commands.append({'argv':command,'exit_code':code,'log':str(bootstrap/name)})
        if code:
            raise RuntimeError(name+'_exit_'+str(code))

    try:
        if list(Path('/dev').glob('nvidia[0-9]*')) or os.environ.get('WORLD_SIZE','1') != '1':
            raise RuntimeError('single_node_zero_gpu_required')
        payload = work/'payload'
        payload.mkdir()
        with tarfile.open(root/'payload.tar.gz') as archive:
            archive.extractall(payload,filter='data')
        prefixes = {}
        vendor = Path(config['vendor_root'])
        for benchmark in ('autologi','lcb'):
            directory = work/('runtime-'+benchmark)
            directory.mkdir()
            with tarfile.open(vendor/('python-'+benchmark+'.tar.gz')) as archive:
                archive.extractall(directory,filter='data')
            prefixes[benchmark] = directory/'python'
        wheels = sorted(str(path) for path in vendor.glob('*.whl'))
        if len(wheels) != 2:
            raise RuntimeError('exact_two_dependency_wheels_required')
        run([str(prefixes['lcb']/'bin/python3'),'-m','pip','install','--no-index','--no-deps',*wheels],'install_lcb.log')
        inference = work/'inference'
        inference.mkdir()
        for benchmark, path in config['inference_files'].items():
            (inference/(benchmark+'.jsonl')).symlink_to(path)
        env['PYTHONPATH'] = str(payload/'src')
        env['PHASE12_CPU_ORIGINAL_MOUNT_NS'] = os.readlink('/proc/self/ns/mnt')
        run(['unshare','--mount','--fork','--kill-child=SIGKILL',str(prefixes['autologi']/'bin/python3'),
             str(payload/'scripts/loopscope/phase12_subset_score.py'),'--mode','code',
             '--inference',str(inference),'--seal',config['seal'],'--records',config['records'],
             '--scoring-root',config['scoring_root'],'--output',str(root/'code'),
             '--python-autologi',str(prefixes['autologi']),'--python-lcb',str(prefixes['lcb']),
             '--work',str(work),'--workers','4'],'scoring.log')
        write(root/'complete.json',{'complete':True,'backend':'linux_namespace_v1',
                                  'expected_records':5835,'elapsed_seconds':time.monotonic()-started})
    except BaseException as error:
        write(root/'failure.json',{'error_type':type(error).__name__,'reason':str(error),
                                 'elapsed_seconds':time.monotonic()-started})
        raise
    finally:
        # The probe is small; scored detail stays in cloud code/scored.jsonl.
        probe = work/'isolation_probe.json'
        if probe.exists():
            write(root/'isolation_probe.json',json.loads(probe.read_text()))
        write(bootstrap/'commands.json',commands)


if __name__ == '__main__':
    main()
