"""Build the read-only seed and completed groups from the previous run."""
import json,sys,shutil,hashlib
from pathlib import Path
from tokenizers import Tokenizer
here=Path(__file__).resolve().parent
m=here/'mount_package';old=here.parent/'nebula_20261123103121'
sys.path[:0]=[str(m/'runtime/src'),str(m/'runtime/scripts/loopscope')]
from resume_io import validate
cfg=json.loads((m/'config.json').read_text())
tok=Tokenizer.from_file(str(next(x for x in here.parents if (x/'资产/数据/phase12').is_dir())/'资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json'))
rows=[]
for name in ['gpqa_main','mmlupro','logiqa2','bbh']:
 rows.extend(map(json.loads,(m/'inputs'/f'{name}.jsonl').open()))
assert len(rows)==2163
counts={};tails=0
for ci,src in enumerate([old/'first_group/raw',old/'second_group/raw',here/'prior_group3']):
 cell=cfg['cells'][ci];name=cell['group_id']
 dest=(m/'output/groups' if ci<2 else m/'seed')/name
 dest.mkdir(parents=True,exist_ok=True)
 total=0
 for rank in range(80):
    shard=f'shard-{rank:03d}.jsonl';data=(src/shard).read_bytes();lines=data.splitlines(keepends=True);valid=[]
    for j,line in enumerate(lines):
        try:r=json.loads(line)
        except (ValueError,UnicodeError):
            if ci<2 or j!=len(lines)-1 or line.endswith(b'\n'):raise
            tails+=1;break
        i=rank+80*j;validate(r,rows[i],cell,ci*len(rows)+i,rank)
        assert tok.decode(r['generated_token_ids'],skip_special_tokens=False)==r['generated_text_with_special_tokens']
        assert tok.decode(r['generated_token_ids'],skip_special_tokens=True)==r['raw_completion']
        assert r['runtime_evidence']['window_zero_based_inclusive']==[18,21] and r['diagnostics']['bank_released'] and not r['diagnostics']['fit_error_count']
        valid.append(line.rstrip(b'\r\n')+b'\n')
    done=src/f'done-{rank:03d}.json'
    if ci<2 or done.exists():
        assert len(valid)==len(range(rank,len(rows),80)) and json.loads(done.read_text())==dict(rows=len(valid),shard=shard)
    (dest/shard).write_bytes(b''.join(valid));total+=len(valid)
    if ci<2:shutil.copyfile(done,dest/done.name)
 if ci<2:
    ready=json.loads((src/'_SUCCESS.json').read_text());assert ready['rows']==total==2163 and ready['config']==cell and len(ready['shards'])==80
    shutil.copyfile(src/'_SUCCESS.json',dest/'_SUCCESS.json')
 counts[name]=total
audit=dict(source_task='01a2063ec16b7183d904afdb429d8a08',reuse=counts,skipped_partial_lines=tails,expected=2163*len(cfg['cells']),remaining=2163*len(cfg['cells'])-sum(counts.values()))
(here/'reuse_audit.json').write_text(json.dumps(audit,indent=2));print(audit)
