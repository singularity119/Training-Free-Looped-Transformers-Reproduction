"""Read existing gold only after the complete gold-free prediction seal."""
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).parent
repo = root.parents[3]
sys.path.insert(0, str(repo / 'src'))
from tflt.loopscope.phase13_2.evaluation_scoring import answer_options, score_sealed, write_score_tables

def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

results = root / 'results_v1'
seal = json.loads((results/'seal.json').read_text())
predictions = read(results/'predictions_sealed.jsonl')
assert seal['rows'] == len(predictions) == 38574
assert all(not r['needs_review'] for r in predictions)
assert len({(r['config_name'],r['identity']) for r in predictions}) == 38574
gold_access = datetime.now(timezone.utc).isoformat()
assert seal['sealed_at'] < gold_access
with (results/'gold_access_started.json').open('x') as f:
    json.dump(dict(gold_read_at=gold_access,sealed_at=seal['sealed_at']),f,indent=2)
manifest = json.loads((root.parent/'freeze_v1/manifest.json').read_text())
panel = read(Path(manifest['panel']))
paths = {
    'mmlu_pro': repo/'.planning/phase13/mmlupro10_20261110/scoring_20261110/gold_join.jsonl',
    'gpqa_main': repo.parent/'资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl',
    'logiqa2': repo.parent/'资产/数据/phase12/gate_a_20261026T0910Z/package/scoring/logiqa2_gold.jsonl',
    'bbh': repo.parent/'资产/数据/phase12/gate_a_20261026T0910Z/package/scoring/bbh_gold.jsonl',
}
selected_ids = {r['identity'] for r in panel}
gold = {}
sources = {}
for benchmark, path in paths.items():
    rows = read(path)
    gm = {r['identity']:r for r in rows}
    assert len(gm) == len(rows)
    if benchmark == 'gpqa_main':
        rng = random.Random(20261008)
        for r in sorted(rows, key=lambda r:int(r['identity'].rsplit(':',1)[1])):
            order = list(range(4)); rng.shuffle(order)
            assert r['option_source_indices'] == order
            assert r['gold_letter'] == 'ABCD'[order.index(0)]
    for p in [r for r in panel if r['benchmark']==benchmark]:
        g = gm[p['identity']]
        options, domain = answer_options(p)
        if benchmark == 'mmlu_pro':
            value = chr(65+g['answer_index'])
        elif benchmark == 'gpqa_main':
            value = g['gold_letter']
        else:
            value = g['target']
            if re.fullmatch(r'\([A-Z]\)', value):
                value = value[1:-1]
            elif benchmark == 'bbh' and p['task']=='boolean_expressions':
                assert value.casefold() in ['true','false']
                value = value.capitalize()
            elif value not in domain:
                matches = [o['label'] for o in options if o['text']==value]
                assert len(matches)==1, (p['identity'], 'unmapped source target')
                value = matches[0]
        assert value in domain
        gold[p['identity']] = value
    sources[benchmark] = str(path)
assert set(gold)==selected_ids
with (results/'gold_mapping.json').open('x') as f:
    json.dump(gold,f,ensure_ascii=False,indent=2)
with (results/'gold_join.json').open('x') as f:
    json.dump(dict(gold_read_at=gold_access,sealed_at=seal['sealed_at'],sources=sources,
                   selected_identities=len(gold),gpqa_shuffle_replayed=True),f,indent=2)
window = next(w for w in manifest['windows'] if w['name']=='w13_17')
rows, summaries = score_sealed(predictions,gold,window['configurations'])
write_score_tables(results/'scores',rows,summaries)
print(json.dumps(dict(rows=len(rows), summaries=len(summaries))))
