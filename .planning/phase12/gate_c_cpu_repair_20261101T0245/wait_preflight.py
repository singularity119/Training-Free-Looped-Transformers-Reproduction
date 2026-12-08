import json,pathlib,subprocess,time
P=pathlib.Path(__file__).parent
last=None
while True:
 r=subprocess.run(['python3',str(P/'check_status.py'),str(P/'preflight')],capture_output=True,text=True,timeout=150)
 if r.returncode:
  print('CHECKER_EXECUTION_ERROR',flush=True);break
 data=json.loads(r.stdout);state=data['tasks'][0]['state']
 if state!=last:print(json.dumps(data),flush=True);last=state
 if state in ('success','failed','unknown'):
  print((P/'preflight/monitor_latest.json').read_text(),flush=True);break
 time.sleep(30)
