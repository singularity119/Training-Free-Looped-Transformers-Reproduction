"""Exercise crash boundaries with real frozen input/output rows, on CPU."""
from pathlib import Path
import sys,json,tempfile
r=Path(__file__).resolve().parent
m=r/'mount_package'
sys.path[:0]=[str(m/'runtime/src'),str(m/'runtime/scripts/loopscope')]
from resume_io import finish_shard
rows=[];cfg=json.loads((m/'config.json').read_text());ci=2;cell=cfg['cells'][ci]
for name in ['gpqa_main','mmlupro','logiqa2','bbh']:
 rows.extend(map(json.loads,(m/'inputs'/f'{name}.jsonl').open()))
done=next((r/'prior_group3').glob('done-*.json'))
name=json.loads(done.read_text())['shard'];rank=int(name[6:9]);records=list(map(json.loads,(r/'prior_group3'/name).open()))
ind=list(range(rank,len(rows),80));assert len(records)==len(ind)
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);group=root/'group';group.mkdir()
 seed=root/'seed'/cell['group_id']/name;seed.parent.mkdir(parents=True)
 seed.write_text(json.dumps(records[0])+'\n')
 calls=[]
 def generate(i):
    if len(calls)==2:raise KeyboardInterrupt()
    calls.append(i);return records[ind.index(i)]
 try:finish_shard(group,root,rows,cell,ci,rank,80,generate)
 except KeyboardInterrupt:pass
 assert calls==ind[1:3] and not (group/name).exists()
 def resume(i):
    assert i not in calls and i!=ind[0];calls.append(i);return records[ind.index(i)]
 finish_shard(group,root,rows,cell,ci,rank,80,resume)
 assert calls==ind[1:] and list(map(json.loads,(group/name).open()))==records
 (group/done.name).unlink()
 finish_shard(group,root,rows,cell,ci,rank,80,lambda _:sys.exit('unexpected generation'))
 assert json.loads((group/done.name).read_text())==json.loads(done.read_text())
print('PASS: partial rank, seed reuse, restart after committed records, restart before done marker')

# Re-enter the actual node coordinator twice with its prior directory present.
# Substitute the GPU inventory and a packed child so the test runs on CPU.
import importlib.util,subprocess,os
from unittest.mock import patch
spec=importlib.util.spec_from_file_location("launcher",m/'bootstrap.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 child=root/'runtime/scripts/loopscope/sfa_worker.py';child.parent.mkdir(parents=True)
 child.write_text('import os\nfrom pathlib import Path\nassert Path(os.environ["Q39_DIAGNOSTICS"]).is_dir()\n')
 (root/'output/node-1').mkdir(parents=True)
 inventory=subprocess.CompletedProcess([],0,'GPU-test,0, test, 1000, test','')
 with patch.object(launcher.platform,'platform',return_value='cpu-test'),patch.object(launcher.subprocess,'run',return_value=inventory),patch.dict(os.environ,CUDA_VISIBLE_DEVICES='0'):
    for _ in range(2):launcher.run_leader(dict(mode='formal',cards=2,packing=1),root,None,1,1)
 assert len(list((root/'output/attempts').glob('node-1-*/complete.json')))==2
print('PASS: two coordinator lifetimes with existing output and unique diagnostics')
