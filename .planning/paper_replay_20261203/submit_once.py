"""Submit once; capture sanitized receipt immediately, then stop local status waiter."""
import argparse
import datetime
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--attempt", type=Path, default=Path(__file__).resolve().parent)
ROOT = parser.parse_args().attempt.resolve()
config = json.loads((ROOT / 'submission.json').read_text())
command = ['/Users/singularity/.local/bin/quakecmd', 'train']
for key, value in config.items():
    command.extend(['--' + key, str(value)])
with (ROOT / 'submission_started.json').open('x') as f:
    json.dump({'command':command,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},f,ensure_ascii=False,indent=2)
child = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
sel = selectors.DefaultSelector()
sel.register(child.stdout,selectors.EVENT_READ)
buffer = ''
receipt = None
decoder = json.JSONDecoder()
while receipt is None:
    events = sel.select(timeout=1)
    for key,_ in events:
        chunk = os.read(key.fileobj.fileno(),65536)
        if not chunk:
            sel.unregister(key.fileobj)
            break
        buffer += chunk.decode(errors='replace')
        for i,ch in enumerate(buffer):
            if ch!='{':continue
            try: value=decoder.raw_decode(buffer[i:])[0]
            except ValueError:continue
            if not isinstance(value,dict):continue
            data=value.get('data',value)
            if isinstance(data,dict) and data.get('modelTrainingJobId') and data.get('trainingJobInfoUrl'):
                if data.get('modelTaskName')!=config['job_name']:raise RuntimeError('receipt_task_mismatch')
                keys=['modelTrainingJobId','modelTaskName','jobName','jobStatus','trainingStartTime','trainingEndTime','fissionJobId','jobViewUrl','trainingJobInfoUrl','globalParams']
                receipt={k:data.get(k) for k in keys}
                with (ROOT/'receipt.json').open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
                print(json.dumps(receipt,ensure_ascii=False),flush=True)
                break
    if child.poll() is not None and not sel.get_map():break
# This terminates only the local status-wait process group, never a cloud job.
if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL);child.wait()
with (ROOT/'client_exit.json').open('x') as f:
    json.dump({'exit_code':child.returncode,'receipt_observed':receipt is not None,
               'local_status_wait_stopped':receipt is not None,
               'cloud_cancellation_called':False},f,indent=2)
if receipt is None:
    errors=[]
    for i,ch in enumerate(buffer):
        if ch!='{':continue
        try:value=decoder.raw_decode(buffer[i:])[0]
        except ValueError:continue
        if isinstance(value,dict) and value.get('success') is False:
            errors.append({k:value[k] for k in ('success','errorCode','errorMsg','errorMessage','message','msg','errorDetail') if k in value})
    with (ROOT/'submission_error.json').open('x') as f:json.dump({'receipt_observed':False,'errors':errors},f,ensure_ascii=False,indent=2)
    print('No receipt captured; inspect existing task before any retry.',flush=True)
