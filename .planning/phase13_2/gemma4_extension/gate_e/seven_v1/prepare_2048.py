from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
from tokenizers import Tokenizer
from postprocess import context, answer_options, read, write_rows, dump
root = Path(__file__).resolve().parent
out = root / 'results_mmlu2048'
out.mkdir(exist_ok=True)
manifest = root / 'runtime/inputs/manifest.json'
_, _, panel, expected = context(manifest)
by_id = {r['identity']: r for r in panel}
source = root / 'terminal_results'
rows = read(source / 'predictions_pending.jsonl')
by_pair = {(r['identity'], r['config_name']): r for r in rows}
tokenizer_file = next(p for p in root.parents if (p/'资产').is_dir())/'资产/数据/phase13_2/gemma4_extension/gemma-4-E4B-it/metadata/tokenizer.json'
tok = Tokenizer.from_file(str(tokenizer_file))
seen = set()
counts = Counter()
for path in (root/'terminal_readback').glob('**/records/*.json'):
    r = json.loads(path.read_text())
    key = (r['identity'], r['config_name'])
    assert key not in seen
    seen.add(key)
    b = r['benchmark']
    if b not in ('gpqa_main','mmlu_pro'):
        continue
    ids = r['generated_ids']
    t = r['generated_text']
    if b == 'mmlu_pro' and len(ids) > 2048:
        assert tok.decode(ids,skip_special_tokens=False) == r['raw_generated_text']
        t = tok.decode(ids[:2048],skip_special_tokens=False)
        counts['prefix_decoded'] += 1
    labels = answer_options(by_id[key[0]])[1]
    match = re.fullmatch(r'Final answer: \(([A-Z])\)', t.rstrip().split('\n')[-1])
    value = match[1] if match and match[1] in labels else None
    pred = by_pair[key]
    if b == 'gpqa_main' or len(ids) <= 2048:
        assert value == pred['prediction']
    pred.update(prediction=value,method='exact_final_line_v1',evaluation_token_cap=2048 if b=='mmlu_pro' else 8192)
    counts[b] += 1
assert len(seen)==len(rows)==15001 and seen==set(by_pair)
write_rows(out/'predictions_pending.jsonl',rows)
for name in ('anonymous_review.jsonl','coverage.json'):
    shutil.copyfile(source/name,out/name)
dump(out/'budget_audit.json',dict(counts=counts,tokenizer_sha256=hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),gold_read=False))
