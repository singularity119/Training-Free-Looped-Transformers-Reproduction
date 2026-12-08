import concurrent.futures, datetime, json, pathlib, re, subprocess, time, urllib.request, os, fcntl
BASE=pathlib.Path(__file__).resolve().parent
ROOT='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/five_bench_a100x6_20261029T024436Z/'
URL='https://quakestudio.alibaba-inc.com/openapi/autoModel/getTrainingJobInfo?empId=557030&projectName=volcano&modelTrainingJobId=4426207'
def oss(op,key=''):
 r=subprocess.run(['/Users/singularity/.local/bin/ossutil',op,ROOT+key,'-e','oss-cn-zhangjiakou.aliyuncs.com'],capture_output=True,timeout=60)
 if r.returncode: raise RuntimeError(r.stderr.decode())
 return r.stdout.decode()
def decode(s):return json.JSONDecoder().raw_decode(s.lstrip())[0]
def poll():
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');p=BASE/stamp;p.mkdir()
 d=json.load(urllib.request.urlopen(urllib.request.Request(URL,data=b'',method='POST'),timeout=20));(p/'status.json').write_text(json.dumps(d));status=d['data']['jobStatus']
 s={'time_utc':stamp,'job':4426207,'status':status}
 if status=='RUNNING':
  listing=oss('ls');(p/'listing.txt').write_text(listing);selected={'recovery_ready.json':'recovery_ready.json'};fail=[]
  for line in listing.splitlines():
   if 'oss://' not in line:continue
   k=line.split()[-1].removeprefix(ROOT)
   if 'failure' in k and k.endswith('.json'):fail.append(k)
   m=re.match(r'(runs/worker-\d+-slot-\d+/(?:progress|generation-progress))/.*json$',k) or re.match(r'(runs/node-\d+/telemetry)-.*json$',k)
   if m:selected[m[1]]=max(selected.get(m[1],''),k)
   elif k.endswith(('env.json','topology.json')):selected[k]=k
  for k in fail:selected[k]=k
  def read(k):
   raw=oss('cat',k);q=p/k;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(raw);return k,decode(raw)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: data=dict(pool.map(read,selected.values()))
  pr=[v for k,v in data.items() if '/progress/' in k];tele=[v for k,v in data.items() if '/telemetry-' in k];top=[v for k,v in data.items() if k.endswith('topology.json')];rec=data['recovery_ready.json']
  assert len(pr)==18 and len(tele)==6 and len(top)==6
  assert rec['prior_successful']+rec['missing']==17035
  assert len({g['uuid'] for t in top for g in t['inventory']})==6
  assert all('A100' in g['name'] and 75*1024<=g['memory_mib']<=85*1024 for t in top for g in t['inventory'])
  assert all(v['target_gold_loaded']==False for v in pr+tele+top)
  assert all(v['resource_policy']['allocator_backend']=='native' and abs(v['resource_policy']['per_process_memory_fraction_readback']-.23)<1e-6 for v in pr)
  peak=max(v for t in tele for v in t['peak_sampled_memory_used_mib_by_gpu'].values())/1024
  s.update(total_completed=rec['prior_successful']+sum(v['completed'] for v in pr),prior_successful=rec['prior_successful'],denominator=17035,sampled_peak_gib=peak,failure_keys=fail,continuous_peak_verified=False)
  if fail or peak>64:s['attention']='ENGINEERING_FAILURE_OR_HEADROOM'
 (p/'summary.json').write_text(json.dumps(s,indent=2));(BASE/'latest.json').write_text(json.dumps(s,indent=2));print(json.dumps(s),flush=True)
 return status not in ('RUNNING','NEW','PENDING','QUEUEING') or 'attention' in s
if __name__=='__main__':
 lock=open(BASE/'monitor.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(BASE/'pid').write_text(str(os.getpid()))
 while True:
  try:
   if poll():
    (BASE/'ATTENTION_REQUIRED').write_text('Terminal status or engineering failure: inspect latest.json. No cloud mutation performed.');break
  except Exception as e:
   err={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':repr(e)}
   with open(BASE/'errors.jsonl','a') as f:f.write(json.dumps(err)+'\n')
   print(json.dumps(err),flush=True)
  time.sleep(3600)
