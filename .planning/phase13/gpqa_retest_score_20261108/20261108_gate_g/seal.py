import json
from collections import Counter
from datetime import datetime, timezone
from extract import ROOT, read, write

preds=read(ROOT/'initial_predictions.jsonl')
blind={x['review_id']:x for i in range(3) for x in read(ROOT/f'blind_review_{i}.jsonl')}
reviews=[x for i in range(3) for x in read(ROOT/f'reviews_{i}.jsonl')]
assert len(reviews)==len({x['review_id'] for x in reviews})==len(blind)==486
assert {x['review_id'] for x in reviews}==set(blind)
rm={x['review_id']:x for x in reviews}
amendments=[]
for i in range(3):
    path=ROOT/f'reviews_{i}_amendments.jsonl'
    if path.exists():
        for r in read(path):
            assert r['review_id'] in rm
            amendments.append(dict(review_id=r['review_id'],previous_prediction=rm[r['review_id']]['predicted_letter'],final_prediction=r['predicted_letter'],reason=r['reason']))
            rm[r['review_id']]=r
reviews=list(rm.values())
for p in preds:
    if p['source']=='automatic':
        assert p['predicted_letter'] in 'ABCD' and p['support_end']>p['support_start']
        continue
    r=rm[p['review_id']];t=blind[p['review_id']]['completion']
    assert r['predicted_letter'] is None or r['predicted_letter'] in list('ABCD')
    assert r['support'] and r['support'] in t, p['review_id']
    start=t.rfind(r['support'])
    p.update(predicted_letter=r['predicted_letter'],source='manual_review',support=r['support'],support_start=start,support_end=start+len(r['support']),review_reason=r['reason'],unresolved_reason=r['reason'] if r['predicted_letter'] is None else None)
assert len(preds)==len({(x['group'],x['identity']) for x in preds})==8064
groups={x['group'] for x in preds}
assert len(groups)==18
identities={x['identity'] for x in preds};assert len(identities)==448
assert all({x['identity'] for x in preds if x['group']==g}==identities for g in groups)
assert sum(x['truncated'] for x in preds)==462
write(ROOT/'predictions_sealed.jsonl',preds)
receipt=dict(sealed_at=datetime.now(timezone.utc).isoformat(),rows=8064,groups=18,identities=448,automatic=7578,manual_reviewed=486,manual_answer=sum(x['predicted_letter'] is not None for x in reviews),unresolved=sum(x['predicted_letter'] is None for x in reviews),gold_read=False,rule='explicit_final_choice_v1',review_files=[f'reviews_{i}.jsonl' for i in range(3)],pre_gold_amendments=amendments)
with (ROOT/'seal.json').open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps(receipt,ensure_ascii=False))
