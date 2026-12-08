import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
panel=[json.loads(x) for x in (BASE/'packing4_20261102T111103Z/panel.jsonl').read_text().splitlines()]
done=[]
for name in ['canary1_20261102T102729Z','packing4_20261102T111103Z']:
    s=json.loads((BASE/name/'verification/summary.json').read_text())
    assert s['valid_pairs']==4 and s['invalid_records']==0
    done+=json.loads((BASE/name/'pairs.json').read_text())
key=lambda x:(x['panel_index'],x['cell_key'])
completed={key(x) for x in done}
assert len(completed)==8
shards=[[],[]];offset=0
for arm in ['Native','LoopK2','C2','A','B','B-MN']:
    rows=[dict(panel_index=p['panel_index'],identity=p['identity'],cell_key=arm) for p in panel if (p['panel_index'],arm) not in completed]
    for i,row in enumerate(rows):shards[(i+offset)%2].append(row)
    offset=(offset+len(rows))%2
assert [len(x) for x in shards]==[1916,1916]
assert not ({key(x) for x in shards[0]} & {key(x) for x in shards[1]})
assert len({key(x) for shard in shards for x in shard}|completed)==3840
for i,shard in enumerate(shards):
    p=ROOT/f'shard{i}';p.mkdir(exist_ok=True)
    with (p/'pairs.json').open('x') as f:json.dump(shard,f,ensure_ascii=False,indent=2)
print('Two disjoint1916pair shards +8retained =3840.')
