import json
import sys
from collections import Counter
from pathlib import Path

repo = next(p for p in Path(__file__).resolve().parents if (p/'src/tflt').is_dir())
sys.path[:0] = [str(repo / 'src'), str(Path(__file__).parent/'runtime/scripts/loopscope/gemma4_extension')]
from evaluation_worker import validate_record, pairs, window_config
from tflt.loopscope.phase13_2.evaluation_contract import read_panel
from tflt.loopscope.phase13_2.evaluation_scoring import prepare_predictions

root = Path(__file__).parent
import argparse
p = argparse.ArgumentParser()
p.add_argument('--readback', required=True,type=Path)
p.add_argument('--manifest',required=True,type=Path)
p.add_argument('--results',required=True,type=Path)
a=p.parse_args()
source=a.readback
manifest = json.loads(a.manifest.read_text())
from postprocess import context
_,window,_,_=context(a.manifest)
panel = read_panel(a.manifest.parent / manifest['panel_relative'])
expected = {i: (cell, row) for i, cell, row in pairs(panel, window['configurations'])}
found = {}
duplicates = []
for path in sorted(source.glob('**/records/*.json')):
    record = json.loads(path.read_text())
    index = record['pair_index']
    cell, row = expected[index]
    validate_record(record,row,cell,window["window"][0],index,manifest["model_key"],manifest["model"])
    if index in found:
        previous=json.loads(found[index].read_text())
        if any(previous[k]!=record[k] for k in ("generated_ids","input_ids","generated_text","stop_reason","config","identity")):
            raise ValueError(f'conflicting duplicate: {index}')
        duplicates.append(str(path.relative_to(source)))
    else:
        found[index] = path
if set(found) != set(expected):
    raise ValueError(f'coverage {len(found)}/{len(expected)}')
out = a.results
out.mkdir(exist_ok=True)
def records():
    for i in sorted(found):
        yield json.loads(found[i].read_text())
predictions, reviews = prepare_predictions(records(), panel, window['configurations'])
for name, rows in [('predictions_pending', predictions), ('anonymous_review', reviews)]:
    with (out / (name + '.jsonl')).open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
audit = dict(status='COVERAGE_VALIDATED', expected_pairs=len(expected), unique_pairs=len(found),
             identical_duplicates=duplicates, missing_pairs=0, invalid_records=0,
             per_configuration=dict(Counter(p['config_name'] for p in predictions)),
             truncated=sum(p['truncated'] for p in predictions), semantic_reviews=len(reviews),
             gold_read=False, prediction_sealed=False, score_status='PENDING_SEMANTIC_REVIEW')
(out / 'coverage.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(audit, ensure_ascii=False))
