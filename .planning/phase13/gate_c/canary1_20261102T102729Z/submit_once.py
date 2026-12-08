import datetime
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / 'submission.json').read_text())
command = ['/Users/singularity/.local/bin/quakecmd', 'train']
for key, value in config.items():
    command.extend(['--' + key, str(value)])
with (ROOT / 'submission_started.json').open('x') as stream:
    json.dump({'command':command,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}, stream, ensure_ascii=False, indent=2)
try:
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    output = result.stdout + result.stderr
    code = result.returncode
except subprocess.TimeoutExpired as exc:
    output = (exc.stdout or b'') + (exc.stderr or b'')
    if isinstance(output, bytes):
        output = output.decode(errors='replace')
    code = 'CLIENT_TIMEOUT_UNCERTAIN'
receipts = []
decoder = json.JSONDecoder()
for i, char in enumerate(output):
    if char != '{':
        continue
    try:
        value = decoder.raw_decode(output[i:])[0]
    except ValueError:
        continue
    if isinstance(value, dict):
        data = value.get('data', value)
        if isinstance(data, dict) and data.get('modelTrainingJobId') and data.get('trainingJobInfoUrl'):
            receipts.append(data)
if receipts:
    data = receipts[0]
    keys = ['modelTrainingJobId','modelTaskName','jobName','jobStatus','trainingStartTime',
            'trainingEndTime','fissionJobId','jobViewUrl','trainingJobInfoUrl','globalParams']
    receipt = {key:data.get(key) for key in keys}
    (ROOT / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
else:
    # Retain only structured public error codes/messages; never raw client credentials.
    errors = []
    for i, char in enumerate(output):
        if char == '{':
            try:
                value = decoder.raw_decode(output[i:])[0]
                if isinstance(value,dict) and value.get('success') is False:
                    errors.append({k:value[k] for k in ('success','errorCode','errorMsg','message') if k in value})
            except ValueError:
                pass
    (ROOT / 'submission_error.json').write_text(json.dumps({'errors':errors,'receipt_observed':False},ensure_ascii=False,indent=2))
    print(json.dumps({'receipt_observed':False,'errors':errors},ensure_ascii=False),flush=True)
(ROOT / 'client_exit.json').write_text(json.dumps({'exit_code':code,'receipt_observed':bool(receipts)},indent=2))

