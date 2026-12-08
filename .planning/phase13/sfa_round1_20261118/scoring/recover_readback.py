from pathlib import Path
import subprocess,json,time,concurrent.futures
b=Path(__file__).resolve().parent.parent
run=b/'nebula/attempts/resume_20261118182041'
d=run/'readback_20261119T013846Z'
dep=json.loads((run/'deployment.json').read_text())
names=['output']+[f'output-g{i}-node{n}' for n in (0,1) for i in range(1,5)]
def fetch(name):
 dest=d/name;dest.mkdir(exist_ok=True)
 for attempt in range(4):
  rc=subprocess.run(['ossutil','cp','-r','--update',dep['oss_root']+'/'+name+'/',str(dest)+'/','--quiet','--include','*.json','--endpoint','oss-cn-zhangjiakou.aliyuncs.com']).returncode
  if not rc:return
  time.sleep(15)
 raise RuntimeError(name)
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(fetch,names))
parent=Path(dep['missing_keys_source']).resolve().parent.parent
mf=parent/'readback_roots.json'
paths=(json.loads(mf.read_text()) if mf.exists() else [str(parent/'output')])+[str(d/n) for n in names]
(d/'readback_roots.json').write_text(json.dumps(paths,indent=2))
subprocess.run([str(b.parents[3]/'资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python'),str(b/'code/verify_readback.py'),'--mode','formal','--output',str(d/'verified'),*paths],check=True)
