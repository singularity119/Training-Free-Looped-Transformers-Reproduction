#!/usr/bin/env python3
"""CPU-only wrapper for existing-output post-hoc parsing; never loads a model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    c = json.loads(Path(args.config).read_text())
    if int(os.environ.get('RANK', '0')) != 0:
        return
    evidence = Path(c['bootstrap_evidence_dir'])
    evidence.mkdir(parents=True, exist_ok=False)
    def write(name, data):
        with (evidence/name).open('x') as f:
            json.dump(data, f, indent=2)
    try:
        if list(Path('/dev').glob('nvidia[0-9]*')):
            raise RuntimeError('CPU_ONLY_REQUIRED')
        write('startup.json', {'python':sys.version, 'cpu_count':os.cpu_count(),
            'gpu_devices':0, 'inference_performed':False})
        local = Path(tempfile.mkdtemp(prefix='phase14-reparse-'))/'runner.py'
        shutil.copyfile(c['runner'], local)
        with (evidence/'runner.log').open('x') as log:
            result = subprocess.run([sys.executable, str(local), '--config', args.config],
                stdout=log, stderr=subprocess.STDOUT, timeout=1800,
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        if result.returncode:
            raise RuntimeError('reparse process exited '+str(result.returncode))
        write('complete.json', {'status':'COMPLETED','inference_performed':False})
    except BaseException as exc:
        write('failure.json', {'exception':type(exc).__name__, 'reason':str(exc)})
        raise


if __name__ == '__main__':
    main()
