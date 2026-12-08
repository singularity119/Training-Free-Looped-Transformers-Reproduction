import json
from pathlib import Path
from contextlib import ExitStack
import torch
from batch_generate import RowBanks
from sfa_runtime import SFARuntime, question_seed
from tflt.loopscope.phase11_adapter import generation_token_metadata
torch.manual_seed(19)
cfg=json.loads((Path(__file__).parent/'package/run.json').read_bytes())
ids=[[0,0,1,4,8,2,9],[1,7,5,2,9,6,1]]
masks=[[0,0,1,1,1,1,1],[1]*7]
metas=[generation_token_metadata(row,mask,[0,1,2],0) for row,mask in zip(ids,masks)]
assert [m['valid_positions'] for m in metas]==[(3,4,6),(1,2,4,5)]
for cell in cfg['cells']:
    banks=[SFARuntime(cell['policy'],2,cell['strength'],cell['m'],b) for b in ('gpqa_main','bbh')]
    router=RowBanks(banks,2)
    with ExitStack() as ctx:
        for i,(bank,meta) in enumerate(zip(banks,metas)):
            ctx.enter_context(bank.question(str(i),meta['position'],meta['valid_positions'],meta['token_ids']))
            assert bank.seed==question_seed(('gpqa_main','bbh')[i],str(i))
        for kind,width in [('prefill',7),('decode',1)]:
            with ExitStack() as step:
                for bank in banks:step.enter_context(bank.forward_context(kind,width))
                for t in range(2):
                    raw=torch.randn(2,width,16); before=raw.clone()
                    out=router(raw,t)
                    assert torch.equal(raw,before)
                    apply=cell['policy']=='current_t' or t==1
                    for i,b in enumerate(banks):
                        rows=list(metas[i]['valid_positions']) if kind=='prefill' else [0]
                        ref=raw[i].clone()
                        if apply:
                            q=b.directions[t if cell['policy']=='current_t' else 0]
                            for j in rows:ref[j]-=cell['strength']*torch.dot(raw[i,j],q)*q
                            assert all(not torch.equal(out[i,j],raw[i,j]) for j in rows)
                        torch.testing.assert_close(out[i],ref)
                        excluded=[j for j in range(width) if j not in rows]
                        assert torch.equal(raw[i,excluded],out[i,excluded])
            if kind=='prefill':saved=[{k:v.clone() for k,v in b.directions.items()} for b in banks]
            else:assert all(torch.equal(v,saved[i][k]) for i,b in enumerate(banks) for k,v in b.directions.items())
    for bank in banks:
        s=bank.compact_summary();assert s['decode_refits']==0 and s['bank_released'] and s['fit_count']==(2 if cell['policy']=='current_t' else 1)
print('PASS: 5 cells, two distinct row banks, unequal masks, excluded rows unchanged, per-row projection, fixed/current schedules, frozen decode directions')
