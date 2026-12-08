"""One fresh publication and one submission; retain platform receipt."""
import json
from pathlib import Path
import re
import signal
import subprocess
import time
import urllib.request

P=Path(__file__).resolve().parent
root=json.loads((P/'deployment.json').read_text())['oss_root']
cli='/Users/singularity/.local/bin/ossutil'
def oss(args):
    r=subprocess.run([cli,*args,'-e','oss-cn-zhangjiakou.aliyuncs.com','--retry-times','0'],capture_output=True,text=True,timeout=90)
    if r.returncode:raise RuntimeError('publication_failed:'+r.stdout[-300:]+r.stderr[-300:])
    return r.stdout
assert 'Object Number is: 0' in oss(['ls',root]),'fresh prefix required'
for name in ('start.py','payload.tar.gz','config.json','submission.json'):
    oss(['cp',str(P/name),root+name])
with (P/'publication.json').open('x') as f:json.dump({'published':True,'root':root},f)
with (P/'submission_started.json').open('x') as f:json.dump({'time':time.time()},f)
receipt=None
with (P/'submit.log').open('x') as log:
    child=subprocess.Popen(json.loads((P/'submit_command.json').read_text()),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(120):
            time.sleep(1)
            text=(P/'submit.log').read_text()
            match=re.search(r'https://quakestudio\.alibaba-inc\.com/openapi/autoModel/getTrainingJobInfo\?empId=557030&projectName=volcano&modelTrainingJobId=\d+',text)
            if match:
                receipt=json.load(urllib.request.urlopen(urllib.request.Request(match[0],data=b'',method='POST'),timeout=20))
                assert receipt['success'] and receipt['data']['modelTaskName']==json.loads((P/'submission.json').read_text())['job_name']
                break
            if child.poll() is not None:break
    finally:
        if child.poll() is None:
            osignal=signal.SIGTERM
            import os
            os.killpg(child.pid,osignal)
            child.wait(timeout=15)
if receipt is None:raise RuntimeError('Submission unconfirmed; do not resubmit; inspect submit.log')
with (P/'receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt),flush=True)
