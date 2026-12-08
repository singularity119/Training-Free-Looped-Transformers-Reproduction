import json
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root/'package'))
from resume_chunks import assignment, recover

old = root.parent/'attempt01/package'
pkg = root/'package'
cfg = json.loads((pkg/'run.json').read_bytes())
orig = json.loads((old/'run.json').read_bytes())
assert {k:v for k,v in cfg.items() if k not in ('output','workers','source_output')} == {k:v for k,v in orig.items() if k not in ('output','workers')}
assert cfg['source_output']==orig['output']!=cfg['output'] and cfg['workers']==24
assert (pkg/'formal.jsonl').read_bytes()==(old/'formal.jsonl').read_bytes()
panel = [json.loads(x) for x in (pkg/'formal.jsonl').read_bytes().split(b'\n') if x]
assert len(panel)==2143 and len(cfg['cells'])==19
for p in pkg.rglob('*.py'):
    compile(p.read_bytes(),str(p),'exec')
with tempfile.TemporaryDirectory() as tmp:
    for count in (7, 2143):
        base=2143
        seen=[]
        for rank in range(24):
            for name, members in assignment(rank,count):
                path=Path(tmp)/name
                # Simulate a partial old eight-rank chunk including a duplicate,
                # wrong configuration, and truncated final line.
                keep=members[::2]
                rows=[dict(pair_index=base+i,identity=panel[i]['identity'],group='LoopK2') for i in keep]
                path.write_text('\n'.join(map(json.dumps, rows+[rows[0],dict(rows[0],group='LoopK3')]))+'\n{')
                def validate(r,i):
                    if (r['group'],r['identity']) != ('LoopK2',panel[i]['identity']):
                        raise ValueError()
                result=recover(path,members,base,validate)
                assert set(result)==set(keep)
                seen.extend(result)
                seen.extend(i for i in members if i not in result)
        assert sorted(seen)==list(range(count))
print('8 -> 24 worker coverage verified; 2143 x 19 = 40717')
