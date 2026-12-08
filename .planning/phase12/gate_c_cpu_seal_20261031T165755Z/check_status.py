import datetime,json,pathlib,urllib.request,subprocess
P=pathlib.Path(__file__).resolve().parent
receipt=json.loads((P/'receipt.json').read_text());job=receipt['data']['modelTrainingJobId'];task_id='job-'+str(job)
try:
 url='https://quakestudio.alibaba-inc.com/openapi/autoModel/getTrainingJobInfo?empId=557030&projectName=volcano&modelTrainingJobId='+str(job)
 d=json.load(urllib.request.urlopen(urllib.request.Request(url,data=b'',method='POST'),timeout=20));assert d['success'] and d['data']['modelTrainingJobId']==job
 status=d['data']['jobStatus'];states={'NEW':'waiting','PENDING':'waiting','QUEUEING':'waiting','RUNNING':'running','FINISHED':'success','SUCCESS':'success','SUCCEEDED':'success','FAILED':'failed','FAIL':'failed','STOPPED':'failed','STOPPING':'failed'};state=states.get(status,'unknown')
 s={'job':job,'status':status,'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'result_validation':'pending'}
 if state=='running':
  root=json.loads((P/'deployment.json').read_text())['oss_root']
  r=subprocess.run(['/Users/singularity/.local/bin/ossutil','ls',root+'progress/','-e','oss-cn-zhangjiakou.aliyuncs.com'],capture_output=True,timeout=20)
  if r.returncode==0:
   import re
   counts=[int(x) for x in re.findall(r'progress-(\d+)\.json',r.stdout.decode())]
   s['parsed_completed']=max(counts,default=0)
  else:s['artifact_query_status']='unavailable'
 (P/'monitor_latest.json').write_text(json.dumps(s,indent=2))
 print(json.dumps({'tasks':[{'id':task_id,'state':state}],'validation':'pending'}))
except Exception:
 print(json.dumps({'tasks':[{'id':task_id,'state':'query_error'}],'validation':'pending'}))
