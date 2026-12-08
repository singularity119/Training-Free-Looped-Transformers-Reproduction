import importlib.util,json
from pathlib import Path
from tflt.loopscope.phase13_runner import load_panel
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('coverage13','scripts/loopscope/phase13_coverage.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
panel=load_panel(ROOT/'panel.jsonl','gpqa_full448');by={p['panel_index']:p for p in panel}
expected=json.loads((ROOT/'new_pairs.json').read_text())
runs=[ROOT/'formal_r1/readback'/f'node-{n}'/'runs' for n in range(2)]
s,missing,invalid=c.inventory(panel,runs,expected)
assert s['invalid_records']==0,invalid
pool=json.loads(Path('../资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json').read_text());inputs={r['identity']:r['input_ids'] for r in pool['rows']}
old=json.loads((ROOT/'compatibility.json').read_text())['old_runtime'];workers=0
for run in runs:
 for w in run.glob('worker-*'):
  env=json.loads((w/'env.json').read_text());assert {k:env[k] for k in old}==old
  workers+=1
 for path in run.glob('*/records/*.jsonl'):
  r=json.loads(path.read_text());assert r['input_token_ids']==inputs[r['identity']]
assert workers==96
out=ROOT/'partial_verification';out.mkdir()
for name,x in [('summary.json',s),('missing-pairs.json',missing),('invalid-records.json',invalid)]:
 (out/name).write_text(json.dumps(x,ensure_ascii=False,indent=2))
print(json.dumps({k:s[k] for k in ['valid_pairs','missing_pairs','invalid_records','valid_by_arm']},ensure_ascii=False))
