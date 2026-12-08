"""Read this exact task and collect the small scoring projection at terminal."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from deploy import OSS, ENDPOINT, OSS_ROOT, RUN


def oss_json(name):
    result=subprocess.run([OSS,'cat',OSS_ROOT+name,'-e',ENDPOINT,'--retry-times','0'],
                          capture_output=True,text=True,timeout=25)
    if result.returncode:
        if 'NoSuchKey' in result.stdout+result.stderr:
            return None
        raise RuntimeError('artifact_query_error: '+name)
    return json.JSONDecoder().raw_decode(result.stdout.lstrip())[0]


def observe(wait=False):
    receipt=json.loads((RUN/'receipt.json').read_text())['data']
    job=receipt['modelTrainingJobId']
    task=receipt['globalParams']['modelTrainingTaskId']
    running={'NEW','PENDING','RUNNING','WAITING','QUEUEING'}
    success={'COMPLETED','SUCCESS','SUCCEEDED','FINISHED'}
    failures={'FAILED','FAIL','STOPPED','CANCELED','CANCELLED'}
    terminal_since=None
    last=None
    errors=0
    while True:
        try:
            request=urllib.request.Request(receipt['trainingJobInfoUrl'],data=b'',method='POST')
            response=json.load(urllib.request.urlopen(request,timeout=20))
            assert response['success'] and response['data']['modelTrainingJobId']==job
            assert response['data']['modelTaskName']==receipt['modelTaskName']
            status=response['data']['jobStatus'].upper()
            errors=0
        except (OSError, ValueError) as error:
            errors+=1
            if not wait or errors>=3:
                raise RuntimeError('three status failures' if errors>=3 else 'status query failed') from error
            time.sleep(60)
            continue
        if status!=last:
            print(json.dumps({'task':task,'job':job,'status':status}),flush=True)
            last=status
        if status in failures or status in success:
            evidence={'task':task,'job':job,'status':status}
            if status in failures:
                evidence['failure']=oss_json('failure.json')
                evidence['commands']=oss_json('commands.json')
            else:
                evidence['complete']=oss_json('complete.json')
                evidence['probe']=oss_json('isolation_probe.json')
                evidence['summary']=oss_json('code/summary.json')
                if not all(evidence[name] for name in ('complete','probe','summary')):
                    terminal_since=terminal_since or time.monotonic()
                    if wait and time.monotonic()-terminal_since<180:
                        time.sleep(30)
                        continue
                    raise RuntimeError('terminal artifacts missing')
                assert evidence['complete']['computation_complete'] is True and evidence['complete']['expected_records']==5835
                assert evidence['probe']['isolation_verified'] is True
                assert evidence['summary']['N']==5835 and len(evidence['summary']['groups'])==10
                projection=RUN/'cloud_changes.jsonl'
                assert not projection.exists()
                subprocess.run([OSS,'cp',OSS_ROOT+'code/changes.jsonl',str(projection),'-e',ENDPOINT,'--retry-times','0'],
                               check=True,capture_output=True,timeout=60)
            with (RUN/'terminal.json').open('x') as stream:
                json.dump(evidence,stream,indent=2)
            return 0 if status in success else 3
        if status not in running:
            raise RuntimeError('unknown status '+status)
        if not wait:
            return 0
        time.sleep(90)


if __name__=='__main__':
    raise SystemExit(observe('--wait' in sys.argv))
