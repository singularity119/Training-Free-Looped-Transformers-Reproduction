"""Deploy the previously admitted B CPU runtime for changed sealed candidates."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import tempfile
import time


def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    root=parser.parse_args().root
    config=json.loads((root/'config.json').read_text())
    seal=json.loads((root/'prediction_seal.json').read_text())
    assert seal['records']==17035 and seal['code_records']==5835 and seal['scoring_targets_joined'] is False
    work=Path(tempfile.mkdtemp(prefix='p12-fc-v1-'))
    payload=work/'payload'
    payload.mkdir()
    env=dict(os.environ,PYTHONPATH=str(payload/'src'),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',
             PHASE12_CPU_ORIGINAL_MOUNT_NS=os.readlink('/proc/self/ns/mnt'))
    commands=[]
    started=time.monotonic()

    def run(argv,name):
        with (root/name).open('x') as stream:
            child=subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            try:
                code=child.wait(timeout=max(1,10800-(time.monotonic()-started)))
            except BaseException:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                raise
        commands.append({'argv':argv,'exit_code':code,'log':name})
        if code:
            raise RuntimeError(name+' exited '+str(code))

    try:
        assert not list(Path('/dev').glob('nvidia[0-9]*')) and os.environ.get('WORLD_SIZE','1')=='1'
        with tarfile.open(root/'payload.tar.gz') as archive:
            archive.extractall(payload,filter='data')
        vendor=Path(config['vendor_root'])
        python={}
        for mode in ('autologi','lcb'):
            prefix=work/mode
            prefix.mkdir()
            with tarfile.open(vendor/f'python-{mode}.tar.gz') as archive:
                archive.extractall(prefix,filter='data')
            python[mode]=str(prefix/'python/bin/python3')
        wheels=sorted(str(path) for path in vendor.glob('*.whl'))
        assert len(wheels)==2
        run([python['lcb'],'-m','pip','install','--no-index','--no-deps',*wheels],'install_lcb.log')
        run(['unshare','--mount','--fork','--kill-child=SIGKILL',python['autologi'],str(payload/'score.py'),
             '--mode','code','--predictions',str(root/'code_predictions.jsonl'),'--old',config['old_scored'],
             '--scoring',config['scoring_root'],'--out',str(root/'code'),'--work',str(work),
             '--python-autologi',python['autologi'],'--python-lcb',python['lcb'],
             '--literal-equivalence',str(root/'literal_equivalence.json')],'scoring.log')
        write(root/'complete.json',{'expected_records':5835,'backend':'linux_namespace_v1',
                                   'computation_complete':True,'elapsed_seconds':time.monotonic()-started})
    except BaseException as error:
        write(root/'failure.json',{'error_type':type(error).__name__,'reason':str(error)})
        raise
    finally:
        probe=work/'isolation_probe.json'
        if probe.exists():
            write(root/'isolation_probe.json',json.loads(probe.read_text()))
        write(root/'commands.json',commands)


if __name__=='__main__':
    main()
