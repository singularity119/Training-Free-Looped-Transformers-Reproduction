"""Validate downloaded records with the retained-run checks, without gold."""
import json,collections
from pathlib import Path
B=Path(__file__).resolve().parent
check=(B/'repair.py').read_text().split('valid={};invalid=[]')[1].split("save(OLD/'retained_verification.json'")[0]
base=B/'formal1_20261110150825'
rows={r['source_index']:r for r in map(json.loads,(base/'package/panel.jsonl').open())}
manifest=json.loads((base/'package/plan_manifest.json').read_text())
configs={g['group_id']:g for g in manifest['groups']}
union={};summaries=[]
for name in ['formal1_20261110150825','repair2_20261110174044','repair5_20261116165644']:
 OLD=B/name;expected={(r['source_index'],r['group_id']) for r in json.loads((OLD/'package/pairs.json').read_text())}
 valid={};invalid=[]
 exec(check)
 assert not (set(valid)&set(union)), 'overlapping runs'
 union.update(valid)
 summaries.append(dict(run=name,valid=len(valid),invalid=invalid,missing=len(expected-set(valid))))
expected={(r['source_index'],g) for r in rows.values() for g in configs}
assert set(union)==expected,(len(union),len(expected-set(union)))
out=B/'verification';out.mkdir(exist_ok=True)
(out/'raw_mapping.json').write_text(json.dumps([dict(source_index=k[0],group_id=k[1],raw_path=v) for k,v in sorted(union.items())],indent=2))
summary=dict(valid_unique=len(union),expected=len(expected),runs=summaries,groups=dict(collections.Counter(g for _,g in union)),gold_loaded=False)
(out/'coverage.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
