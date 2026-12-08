import os,sys,json,pathlib,concurrent.futures,multiprocessing,subprocess
os.environ['PYTHONHASHSEED']='0'
P=pathlib.Path(__file__).parent
sys.path.insert(0,str(P.parents[2]/'src'))
from tflt.loopscope.phase12_followup_scoring import extract_one

def work(raw):return extract_one({'benchmark':'autologi'},raw)
if __name__=='__main__':
 u='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/cpu_seal_20261031T165755Z/sealed/chunks/part-000000.jsonl'
 r=subprocess.run(['/Users/singularity/.local/bin/ossutil','cat',u,'-e','oss-cn-zhangjiakou.aliyuncs.com'],capture_output=True,text=True,timeout=20);rows=[]
 for l in r.stdout.splitlines():
  try:rows.append(json.loads(l))
  except json.JSONDecodeError:pass
 tasks=[r['raw_record']['raw_completion'] for r in rows]
 serial=[work(raw) for raw in tasks]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:parallel=list(pool.map(work,tasks))
 assert len(tasks)==100 and serial==parallel
 assert all(d['extraction_status']=='ok' for d in serial)
 (P/'seeded_parallel_test.json').write_text(json.dumps({'samples':100,'all_ok':True,'serial_parallel_exact':True,'parser_python_hash_seed':'0'},indent=2))
 print('100 prior MemoryError samples: all ok, exact serial/parallel match with seed0')
