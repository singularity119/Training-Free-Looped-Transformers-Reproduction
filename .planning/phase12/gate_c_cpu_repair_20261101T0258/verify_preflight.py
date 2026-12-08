"""Independent OSS readback admission for this authorized CPU resubmission."""
import collections,json,pathlib,subprocess,urllib.request,importlib.util
P=pathlib.Path(__file__).parent/'preflight';root=json.loads((P/'deployment.json').read_text())['oss_root']
receipt=json.loads((P/'receipt.json').read_text());u=receipt['data']['trainingJobInfoUrl']
d=json.load(urllib.request.urlopen(urllib.request.Request(u,data=b'',method='POST'),timeout=20));assert d['success'] and d['data']['modelTrainingJobId']==4436353
assert d['data']['jobStatus'].strip().upper() in {'FINISHED','COMPLETED','SUCCESS','SUCCEEDED'},d['data']['jobStatus']
(P/'platform_success.json').write_text(json.dumps(d,indent=2))
def read(name):
 r=subprocess.run(['/Users/singularity/.local/bin/ossutil','cat',root+name,'-e','oss-cn-zhangjiakou.aliyuncs.com'],capture_output=True,text=True,timeout=30);assert r.returncode==0,name
 data=json.JSONDecoder().raw_decode(r.stdout.lstrip())[0];(P/('readback_'+name)).write_text(json.dumps(data,ensure_ascii=False,indent=2));return data
report=read('preflight_complete.json');comparison=read('preflight_comparison.json');raw=read('raw_validation.json');startup=read('parser_startup.json');cpu=read('cpu_started.json')
assert report['status']=='PREFLIGHT_PASS' and report['engineering_errors']==0 and report['serial_parallel_exact'] is True
assert report['platform'].startswith('Linux-') and report['parser_python_hash_seed']=='0' and report['torch_imported'] is False
assert raw['records']==raw['unique']==17035 and raw['missing']==0 and not raw['target_gold_loaded']
assert startup['torch_imported'] is False and int(startup['VmSize'].split()[0])<512*1024
assert cpu['parser_python_hash_seed']=='0' and cpu['workers']==6
assert comparison['serial']==comparison['parallel'] and comparison['synthetic_n']==5 and not comparison['target_gold_loaded']
serial=comparison['serial'];plans=comparison['sample_identities'];assert len(plans)==report['real_samples'] and 215<=len(plans)<=220 and len(serial)==len(plans)+5
assert len({(r['identity'],r['cell_id'],r['rollout_id']) for r in plans})==len(plans)
assert all(x['extraction_status']=='ok' for x in serial[:5])
assert serial[0]['value']=="['red', 'blue']" and serial[1]['value']=={'House 1':{'Color':'red'}} and serial[2]['value']==42
assert serial[3]['code']=='print(42)' and serial[4]['primary']['value']=='A' and serial[4]['author_control']['value']=='A'
def engineering(x):
 if isinstance(x,dict):return x.get('extraction_status') in {'PARSER_ERROR','OUTER_TIMEOUT','ENVIRONMENT_ERROR','engineering_missing'} or any(engineering(v) for v in x.values())
 if isinstance(x,list):return any(engineering(v) for v in x)
 return False
assert not engineering(serial)
bench=collections.Counter(r['benchmark'] for r in plans)
assert bench['autologi']>=100 and bench['zebralogic']>=100 and all(bench[b]>=5 for b in ['aime2025','livecodebench','supergpqa'])
counts=collections.Counter((p['benchmark'],e['extraction_status']) for p,e in zip(plans,serial[5:]))
assert counts=={(('livecodebench' if r['benchmark']=='livecodebench_v5' else r['benchmark']),r['status']):r['n'] for r in report['status_counts']}
for plan,e in zip(plans,serial[5:]):
 if plan['benchmark']=='aime2025':assert e['process_limits']['address_space_bytes']==512*1024*1024
 if plan['benchmark']=='supergpqa':assert all(e[k]['process_limits']['address_space_bytes']==512*1024*1024 for k in ('primary','author_control'))
verified={**report,'independent_oss_readback':'PASS','sample_count_recomputed':dict(bench),'comparison_recomputed':True,'synthetic_values_verified':True}
(P/'verified_preflight.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2));print(json.dumps(verified,ensure_ascii=False))
