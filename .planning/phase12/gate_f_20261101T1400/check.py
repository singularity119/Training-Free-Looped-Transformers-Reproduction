"""Bounded read-only check of this exact CPU scoring attempt and small artifacts."""
import datetime
import json
from pathlib import Path
import subprocess
import time
import urllib.request

P=Path(__file__).resolve().parent

def oss_json(root,name):
    r=subprocess.run(['/Users/singularity/.local/bin/ossutil','cat',root+name,'-e','oss-cn-zhangjiakou.aliyuncs.com','--retry-times','0'],capture_output=True,text=True,timeout=20)
    if r.returncode:
        if 'NoSuchKey' in r.stdout+r.stderr:return None
        raise RuntimeError('artifact_query_error')
    return json.JSONDecoder().raw_decode(r.stdout.lstrip())[0]


def check():
    receipt=json.loads((P/'receipt.json').read_text())['data']
    job=receipt['modelTrainingJobId']
    root=json.loads((P/'deployment.json').read_text())['oss_root']
    state='query_error';revision='query_error';validation='pending'
    small=dict(job=job,task=receipt['globalParams']['modelTrainingTaskId'],time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        url=receipt['trainingJobInfoUrl']
        d=json.load(urllib.request.urlopen(urllib.request.Request(url,data=b'',method='POST'),timeout=20))
        assert d['success'] and d['data']['modelTrainingJobId']==job and d['data']['modelTaskName']==receipt['modelTaskName']
        status=str(d['data']['jobStatus']).upper();small['status']=status
        mapping={'NEW':'waiting','PENDING':'waiting','WAITING':'waiting','QUEUEING':'waiting','RUNNING':'running',
                 'COMPLETED':'success','SUCCESS':'success','SUCCEEDED':'success','FINISHED':'success',
                 'FAILED':'failed','FAIL':'failed','STOPPED':'failed','STOPPING':'failed'}
        state=mapping.get(status,'unknown');revision='scheduler_'+status
        if state in ('running','success','failed'):
            failure=oss_json(root,'failure.json')
            if failure:
                (P/'failure_readback.json').write_text(json.dumps(failure,indent=2))
                state='failed';revision='runtime_failure'
        if state=='success':
            done=oss_json(root,'complete.json');summary=oss_json(root,'code/summary.json');probe=oss_json(root,'isolation_probe.json')
            if done and summary and probe:
                for name,value in [('complete_readback.json',done),('code_summary.json',summary),('isolation_probe.json',probe)]:
                    (P/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
                groups=summary.get('groups',[])
                valid=(done.get('complete') is True and done.get('expected_records')==5835
                       and summary.get('complete') is True and probe.get('isolation_verified') is True
                       and len(groups)==10 and sum(row['planned_n'] for row in groups)==5835
                       and all(row['complete'] and row['environment_or_missing_n']==0 for row in groups))
                validation='validated' if valid else 'invalid';small['artifacts_validated']=valid
            else:
                old=json.loads((P/'monitor_latest.json').read_text()) if (P/'monitor_latest.json').exists() else {}
                since=old.get('completion_wait_since',time.time());small['completion_wait_since']=since
                validation='pending' if time.time()-since<300 else 'invalid'
    except Exception as error:
        small['query_error_type']=type(error).__name__;state='query_error';revision=type(error).__name__
    small.update(monitor_state=state,evidence_revision=revision,validation=validation)
    temp=P/'monitor_latest.tmp';temp.write_text(json.dumps(small,indent=2));temp.replace(P/'monitor_latest.json')
    return {'tasks':[{'id':'job-'+str(job),'state':state,'evidence_revision':revision}],'validation':validation}


if __name__=='__main__':
    print(json.dumps(check()))
