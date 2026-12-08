"""One observer for both disjoint full-generation jobs."""
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
tasks=[];snapshots=[]
for i in range(2):
    folder=ROOT.parent/f'shard{i}'/'monitor'
    r=subprocess.run(['/usr/bin/python3',str(folder/'check.py')],capture_output=True,text=True,timeout=75)
    if r.returncode:raise RuntimeError('shard_checker_failed')
    result=json.loads(r.stdout);tasks.extend(result['tasks'])
    snapshots.append(json.loads((folder/'latest.json').read_text()))
tmp=ROOT/'latest.tmp';tmp.write_text(json.dumps(snapshots,ensure_ascii=False,indent=2));tmp.replace(ROOT/'latest.json')
print(json.dumps({'tasks':tasks,'validation':'pending'}))
