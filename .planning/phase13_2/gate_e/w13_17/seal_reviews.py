import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).parent
sys.path.insert(0, str(root.parents[3]/'src'))
from tflt.loopscope.phase13_2.evaluation_scoring import resolve_reviews

out = root/'results_v1'
def read(path):
    return [json.loads(line) for line in path.open() if line.strip()]
reviews = read(out/'anonymous_review.jsonl')
by_id = {r['review_id']:r for r in reviews}
merged = {}
for shard in range(3):
    expected = {r['review_id'] for r in read(out/f'review_shard_{shard}.jsonl')}
    decisions = json.loads((out/f'review_decisions_{shard}.json').read_text())
    assert set(decisions)==expected, (shard,len(decisions),len(expected))
    assert not (set(merged)&set(decisions))
    for key, d in decisions.items():
        assert d['prediction'] is None or d['prediction'] in by_id[key]['answer_domain']
        assert isinstance(d['reason'],str) and d['reason']
        assert isinstance(d['evidence'],str) and d['evidence']
        snippet = d['evidence'].split(': ',1)[-1]
        assert snippet in by_id[key]['text'], (key,'evidence snippet differs')
    merged.update(decisions)
assert set(merged)==set(by_id)
predictions = resolve_reviews(read(out/'predictions_pending.jsonl'), reviews, merged)
assert len(predictions)==38574
with (out/'review_decisions.json').open('x') as f:
    json.dump(merged,f,ensure_ascii=False,indent=2)
with (out/'predictions_sealed.jsonl').open('x') as f:
    for row in predictions:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
seal = dict(window='w13_17',rows=len(predictions),gold_read=False,
            semantic_reviews=len(reviews),evidence_substrings_verified=len(merged),
            sealed_at=datetime.now(timezone.utc).isoformat(),
            prediction_file='predictions_sealed.jsonl',manifest=str(root.parent/'freeze_v1/manifest.json'))
with (out/'seal.json').open('x') as f:
    json.dump(seal,f,ensure_ascii=False,indent=2)
print(json.dumps(seal))
