from pathlib import Path
import urllib.request,concurrent.futures,time,json
H=Path('/Users/singularity/Desktop/tflt_digai/资产/数据/phase13/hpc_gpqa_history/20261103_d4_ranges');H.mkdir(exist_ok=True)
base='https://raw.githubusercontent.com/singularity119/Training-Free-Looped-Transformers-Reproduction/996f2ad29ed2de150199f7b618f36a765b0dbc7c/.planning/phase13/gpqa_d4_raw/20261103T083500Z/'
sizes=[41943040,33552918];step=512*1024
jobs=[(n,a,min(a+step,s)-1,s) for n,s in enumerate(sizes) for a in range(0,s,step)]
def get(j):
 n,a,b,s=j;p=H/f'{n}-{a}.chunk'
 if p.exists() and p.stat().st_size==b-a+1:return
 for attempt in range(3):
  try:
   req=urllib.request.Request(base+f'phase11_d4_gpqa_main.tar.gz.part-{n:03d}?chunk={a}',headers={'Range':f'bytes={a}-{b}'})
   with urllib.request.urlopen(req,timeout=40) as r:
    assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{s}'
    data=r.read();assert len(data)==b-a+1
   p.write_bytes(data);return
  except Exception:
   if attempt==2:raise
with concurrent.futures.ThreadPoolExecutor(16) as e:
 for i,_ in enumerate(e.map(get,jobs)):
  if i%16==0:print('chunks',i+1,'/',len(jobs),flush=True)
for n,s in enumerate(sizes):
 p=H/f'phase11_d4_gpqa_main.tar.gz.part-{n:03d}'
 with p.open('wb') as f:
  for a in range(0,s,step):f.write((H/f'{n}-{a}.chunk').read_bytes())
 assert p.stat().st_size==s
(H/'download_receipt.json').write_text(json.dumps({'base':base,'part_sizes':sizes,'total_bytes':sum(sizes),'http_range_all_verified':True},indent=2))
print('COMPLETE',sum(sizes),flush=True)
