"""Score only after the blind review has been finalized."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
analysis = here / 'analysis'
sealed = analysis / 'sealed.jsonl'
seal = json.loads((analysis / 'seal.json').read_bytes())
assert seal['sha256'] == hashlib.sha256(sealed.read_bytes()).hexdigest()
rows = [json.loads(line) for line in sealed.open()]
panel = [json.loads(line) for line in (here/'package/formal.jsonl').open()]
assert len(rows) == len(panel) == 2143
assert all((r['config'], r['identity'],r['bench']) == ('Loop_K2',p['identity'],p['benchmark']) for r,p in zip(rows,panel))
gold = json.loads((here.parents[1]/'gate_e/w15_19/results_v1/gold_mapping.json').read_bytes())
assert set(gold) == {r['identity'] for r in rows}
counts = Counter()
for r in rows:
    b, pred = r['bench'], r['prediction']
    key = 'U' if pred is None else 'C' if pred == gold[r['identity']] else 'W'
    counts[b,key] += 1
    counts[b,'truncated'] += int(r['truncated'])
benchmarks = dict(gpqa_main=428,mmlu_pro=1203,logiqa2=256,bbh=256)
report = {}
for b,n in benchmarks.items():
    v = {k: counts[b,k] for k in ('C','W','U','truncated')}
    assert v['C'] + v['W'] + v['U'] == n
    report[b] = dict(v,n=n,acc=100*v['C']/n)
mean = sum(item['acc'] for item in report.values())/4
historical = Path('资产/报告/phase13_2/llama32_3b_instruct/gate_e_w15_19_5138034/summary.csv')
with historical.open(encoding='utf-8-sig') as f:
    native = float(next(r for r in csv.DictReader(f) if r['config']=='Native')['Mean4'])
result = dict(task=5154625, hardware='PPU-ZW810E', config='Loop_K2',window=[15,19],
              benchmarks=report,Mean4=mean,Native_Mean4=native,delta_native_pp=mean-native,
              seal_sha256=seal['sha256'])
(analysis/'scores.json').write_text(json.dumps(result,indent=2))
