import json
from pathlib import Path
import subprocess
import sys
import urllib.request

uri='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/q35ablarge01/'
listing=subprocess.check_output(['/Users/singularity/.local/bin/ossutil','-e','oss-cn-zhangjiakou.aliyuncs.com','ls',uri],text=True)
actual={}
for line in listing.splitlines():
    fields=line.split()
    if fields and fields[-1].startswith(uri) and not fields[-1].endswith('/'):
        actual[fields[-1][len(uri):]]=int(fields[4])
root=Path('package')
wanted={str(p.relative_to(root)):p.stat().st_size for p in root.rglob('*') if p.is_file()}
if wanted!=actual:
    raise RuntimeError(f'upload incomplete: {sum(actual.get(k)==v for k,v in wanted.items())}/{len(wanted)} objects present at expected size')
print(f'OSS files verified by path and size: {len(wanted)}',flush=True)
with Path('submit_result.log').open('x') as log:
    subprocess.run([sys.executable,'submit_once.py'],stdout=log,stderr=subprocess.STDOUT,check=True)
r=json.loads(Path('receipt.json').read_bytes())
with urllib.request.urlopen(r['trainingJobInfoUrl'],timeout=30) as response:
    j=json.load(response)['data']
assert str(r['modelTrainingJobId'])==str(j['modelTrainingJobId']) and r['modelTaskName']==j['modelTaskName']
summary={k:j.get(k) for k in ('jobViewUrl','modelTrainingJobId','modelTaskName','jobStatus','quotaProject','gpuType','trainNodeNum')}
Path('status_readback.json').write_text(json.dumps(summary,indent=2))
print(summary)
