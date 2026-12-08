"""Freeze reverse and random controls from calibration curves only."""
import csv
import json
import random
from pathlib import Path
import numpy as np
from tflt.loopscope.phase13_2.aggregation import load_inputs, aggregate
from tflt.loopscope.phase13_2.selector import analyze

here = Path(__file__).resolve().parent
repo = here.parents[2]
data, meta = load_inputs(repo)
channel = ('native_sdpa','Panswer')
bundle = aggregate(data, meta, set(data[channel[0]][channel[1]]), [channel])
curves = bundle['combined']['channels']['/'.join(channel)]
point, boot = curves['point'], curves['bootstrap']
reverse = analyze(-point, -boot)
saved = json.loads((here.parent/'gate_d/analysis_v1/selections.json').read_text())['native_sdpa/main/Panswer/combined']['candidates']
rows = []
for c, orig in zip(reverse['candidates'],saved):
    s, e = c['start'], c['stop_exclusive']
    assert np.allclose([c['G_H'],c['G_K']],[-orig['G_H'],-orig['G_K']])
    rh = (boot[:,0,e]-boot[:,0,s])/4
    rk = (boot[:,1,s]-boot[:,1,e])/4
    projected = (rh+rk)/2
    rows.append(dict(start=s,stop=e,reverse_H=c['G_H'],reverse_KL=c['G_K'],
                     strict=c['EligibleV3'],strict_score=c['S_RATE_TURN'],
                     reverse_score=float(np.quantile(projected,.05)), reasons=c['v3_failure_reasons']))
pool = [r for r in rows if r['start'] not in (13,15)]
ordered = sorted(pool,key=lambda r:(not r['strict'],-(r['strict_score'] if r['strict'] else r['reverse_score']),r['start']))
selected = [r['start'] for r in ordered[:2]]
seed = 20261130
random_pool = sorted(r['start'] for r in pool if r['start'] not in selected)
control = random.Random(seed).sample(random_pool,2)
cfg = dict(selector='native_sdpa/main/Panswer/combined', rule='Run v3.1 on negated point and paired bootstrap curves. Fill strict vacancies by descending 5th percentile of (-G_H-G_K)/2 across original joint bootstrap draws. Ties: ascending start.',bootstrap_seed=20261116,replicates=2000,n=bundle['combined']['n'],candidates=rows,excluded_starts=[13,15],reverse_starts=selected,random_pool=random_pool,random_seed=seed,random_starts=control,top5=list(csv.DictReader((here/'top5.csv').open())),expected=42860)
with (here/'freeze.json').open('x') as f:json.dump(cfg,f,indent=2)
print(selected,control,[(r['start'],round(r['reverse_score'],6)) for r in rows])
