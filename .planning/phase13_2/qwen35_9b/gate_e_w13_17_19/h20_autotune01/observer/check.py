import json, subprocess, urllib.request
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
receipt=json.loads((root.parent/'receipt.json').read_bytes())
req=urllib.request.Request(receipt['trainingJobInfoUrl'],data=b'',method='POST')
with urllib.request.urlopen(req,timeout=12) as handle:
    res=json.load(handle)
d=res['data']
assert res['success'] and str(d['modelTrainingJobId'])==str(receipt['modelTrainingJobId'])
status=d['jobStatus'].upper()
state='waiting' if status in ('NEW','WAITING','QUEUEING','PENDING','SUBMITTED','SCHEDULING','CREATED') else 'running'
if status in ('FAILED','STOPPED','KILLED','CANCELED','CANCELLED','FAIL'):
    state='failed'
prefix='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/q359w13h20t1/output/'
if state!='waiting':
    cmd=[shutil.which('ossutil'),'cp','-f',prefix+'tuning-results.json',str(root/'ranking.tmp'),'-e','oss-cn-zhangjiakou.aliyuncs.com']
    proc=subprocess.run(cmd,capture_output=True,timeout=25)
    if proc.returncode==0:
        report=json.loads((root/'ranking.tmp').read_bytes())
        assert len(report)==8
        (root/'ranking.tmp').replace(root/'ranking.json')
        state='success' if any(r['status']=='success' for r in report) else 'failed'
    elif status in ('FINISHED','SUCCESS','SUCCEEDED','COMPLETED'):
        state='failed'
(root/'scheduler.json').write_text(json.dumps(dict(status=status)))
print(json.dumps(dict(tasks=[dict(id='tuning-'+str(d['modelTrainingJobId']),state=state)],validation='validated' if state=='success' else 'pending')))
