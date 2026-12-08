import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3];S=R/'.planning/phase13/gpqa_partial_parse/20261103_snapshot'
rows=json.loads((S/'predictions_sealed.json').read_text());arms=['Native','LoopK2','C2','A','B','B-MN']
sets=[{r['identity'] for r in rows if r['cell_key']==a} for a in arms];common=set.intersection(*sets)
panel=[json.loads(x) for x in (R/'.planning/phase13/gpqa_full/expand_20261103T024500Z/panel.jsonl').read_text().splitlines()]
members=[p for p in panel if p['identity'] in common];excluded=[p for p in panel if p['identity'] not in common]
assert len({(r['identity'],r['cell_key']) for r in rows})==2633
for name,data in [('members.json',members),('excluded_incomplete.json',excluded),('selection.json',{'criterion':'all six arms have valid raw in accepted snapshot, independent of predictions and gold','common_N':len(members),'incomplete_N':len(excluded),'population_N':448,'gold_read_during_selection':False,'source':str(S/'predictions_sealed.json')})]:
 p=H/name;assert not p.exists();p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print(len(members),len(excluded))
