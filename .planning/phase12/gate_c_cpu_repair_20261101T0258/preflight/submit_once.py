import pathlib,json,subprocess,os,signal,time,re,urllib.request
p=pathlib.Path(__file__).parent
assert (p/'deployment.json').exists()
old=p.parent/'old_stop_readback.json'
assert json.loads(old.read_text())['data']['jobStatus']=='STOPPED'
assert json.loads((p.parent/'previous_preflight_terminal.json').read_text())['data']['jobStatus']=='FAILED'
with (p/'submission_started.json').open('x') as f:json.dump({'time':time.time()},f)
cmd=json.loads((p/'submit_command.json').read_text());receipt=None
with (p/'submit.log').open('w') as log:
 child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  for _ in range(120):
   time.sleep(1);text=(p/'submit.log').read_text();match=re.search(r'https://quakestudio\.alibaba-inc\.com/openapi/autoModel/getTrainingJobInfo\?empId=557030&projectName=volcano&modelTrainingJobId=\d+',text)
   if match:
    receipt=json.load(urllib.request.urlopen(urllib.request.Request(match[0],data=b'',method='POST'),timeout=20));assert receipt['success'];assert receipt['data']['modelTaskName']==json.loads((p/'submission.json').read_text())['job_name'];break
   if child.poll() is not None:break
 finally:
  if child.poll() is None:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15)
if receipt is None:
 (p/'submission_unknown.json').write_text('{"do_not_resubmit":true}');raise RuntimeError('No confirmed receipt; inspect log before any retry')
(p/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
