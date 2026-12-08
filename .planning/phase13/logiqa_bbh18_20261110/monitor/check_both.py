"""Observe old surviving node and disjoint new repair using one monitor."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
def check(path):
    p=subprocess.run(['/usr/bin/python3',str(path)],capture_output=True,text=True,timeout=90,check=True)
    return json.loads(p.stdout)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    results=list(pool.map(check,[ROOT/'check.py',ROOT/'repair/check.py']))
print(json.dumps({'tasks':[t for r in results for t in r['tasks']], 'validation':'pending'}))
