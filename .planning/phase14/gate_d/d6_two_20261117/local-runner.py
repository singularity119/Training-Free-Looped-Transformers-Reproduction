"""Frozen Phase13 parsers, anonymous review export, then sealed CPU scoring."""
import argparse
import collections
import datetime
import importlib.util
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GROUPS = ('CE', 'SP', 'FROB')
REMOTE_READ = False

def content(p):
    s = str(p)
    if REMOTE_READ and s.startswith('/jindofs_temp/'):
        uri = s.replace('/jindofs_temp/', 'oss://sampool-bucket/deltalake/other_sample/', 1)
        r = subprocess.run(['/Users/singularity/.local/bin/ossutil', 'cat', uri, '--quiet',
             '-e', 'oss-cn-zhangjiakou.aliyuncs.com', '--retry-times', '0',
             '--connect-timeout','10','--read-timeout','60'], capture_output=True, timeout=90)
        if r.returncode: raise RuntimeError('OSS_READ_FAILED: '+s)
        return r.stdout.decode('utf-8')
    return Path(p).read_text()

def read(p):
    return [json.loads(x) for x in content(p).split('\n') if x.strip()]

def write(p, x):
    with Path(p).open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2)

def lines(p, xs):
    with Path(p).open('x') as f:
        for x in xs:
            f.write(json.dumps(x, ensure_ascii=False)+'\n')

def prepare(c):
    out = Path(c['output']); out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('frozen', c['parsers'])
    parser = importlib.util.module_from_spec(spec); spec.loader.exec_module(parser)
    predictions, pending, keys = [], [], set()
    common = None
    for group in GROUPS:
        inputs = read(Path(c['roots'][group])/'inputs/panel.jsonl')
        by_id = {r['identity']: r for r in inputs}
        rows = json.loads(content(Path(c['oldscore_root'])/(group+'_extraction_sealed.json')))['records']
        assert len(inputs) == len(by_id) == len(rows) == 448
        assert set(by_id) == {r['identity'] for r in rows}
        if common is None: common = set(by_id)
        assert set(by_id) == common
        with ThreadPoolExecutor(max_workers=12) as pool:
            raws = list(pool.map(lambda r: json.loads(content(r['record'])), rows))
        for r, raw in zip(rows, raws):
            item = by_id[r['identity']]
            assert raw['identity'] == r['identity'] and raw['source_index'] == item['source_index']
            assert raw['group_id'] == group and raw['status'] == 'OK'
            assert raw['input_token_ids'] == item['input_ids']
            key = (group, r['identity']); assert key not in keys; keys.add(key)
            rid = 'R%04d' % len(predictions)
            t = raw['generated_text']; choices = item['choices']
            a = parser.auto(t, choices, raw['truncated'])
            pred = dict(review_id=rid, group=group, identity=r['identity'], raw_path=r['record'],
                        choices=choices, truncated=raw['truncated'], generated_tokens=raw['generated_tokens'],
                        A=a['predicted_letter'] if a else None, B=parser.strict(t, choices),
                        A_source='automatic' if a else 'pending', evidence=a)
            predictions.append(pred)
            if not a:
                pending.append(dict(review_id=rid, choices=choices, completion=t, truncated=raw['truncated']))
    assert len(predictions) == len(keys) == 1344
    lines(out/'initial_predictions.jsonl', predictions)
    lines(out/'anonymous_pending.jsonl', pending)
    write(out/'prepare_summary.json', dict(records=1344, pending=len(pending), gold_read=False,
          inference_performed=False, sources=collections.Counter(x['A_source'] for x in predictions),
          parsers=['semantic_final_choice_v1','exact_final_line_v1'], original_budget=8192,
          evaluation_budget=8192, posthoc=True))
    print(json.dumps(dict(status='READY_FOR_BLIND_REVIEW', records=1344, pending=len(pending))))

def score(c):
    out = Path(c['output']); out.mkdir(parents=True, exist_ok=False)
    initial = read(Path(c['prepared'])/'initial_predictions.jsonl')
    reviews = read(c['reviews']); rv = {x['review_id']: x for x in reviews}
    pending = {x['review_id'] for x in initial if x['A_source'] == 'pending'}
    assert len(rv) == len(reviews) and set(rv) == pending
    blind = {x['review_id']:x for x in read(Path(c['prepared'])/'anonymous_pending.jsonl')}
    assert set(blind) == pending
    need = [x for x in initial if x['review_id'] in pending]
    with ThreadPoolExecutor(max_workers=12) as pool:
        current = list(pool.map(lambda x: json.loads(content(x['raw_path'])), need))
    raw_by_id = dict(zip((x['review_id'] for x in need), current))
    seen = {}
    for x in initial:
        # Only pending cases require a raw reread; automatic evidence was frozen at prepare.
        t = None
        if x['review_id'] in rv:
            raw = raw_by_id[x['review_id']]; t = raw['generated_text']
            case = blind[x['review_id']]
            assert t == case['completion'] and x['choices'] == case['choices']
            assert raw['truncated'] == case['truncated'] == x['truncated']
            assert raw['identity'] == x['identity'] and raw['group_id'] == x['group']
            r = rv[x['review_id']]
            assert r['prediction'] is None or r['prediction'] in 'ABCD'
            assert 0 <= r['support_start'] < r['support_end'] <= len(t)
            assert t[r['support_start']:r['support_end']] == r['support'] and r['reason']
            x.update(A=r['prediction'], A_source='anonymous_semantic_review', evidence=r)
        assert x['A_source'] != 'pending'
        if t is not None:
            key = (tuple(x['choices']), t, x['truncated'])
            if key in seen: assert seen[key] == x['A']
            seen[key] = x['A']
    assert len(initial) == 1344
    lines(out/'sealed_predictions.jsonl', initial)
    write(out/'seal.json', dict(records=1344, gold_read=False, inference_performed=False,
          posthoc=True, sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          sources=collections.Counter(x['A_source'] for x in initial)))
    # Gold is first opened only after all predictions and their evidence are sealed.
    gold = read(Path(c['oldscore_root'])/'scored_records.jsonl')
    gt = {(x['group_id'], x['identity']): x['gold'] for x in gold}
    assert len(gt) == len(gold) == 1344
    assert set(gt) == {(x['group'], x['identity']) for x in initial}
    counts = {g: {p: collections.Counter() for p in ['A','B']} for g in GROUPS}
    scored = []
    for x in initial:
        y = gt[x['group'], x['identity']]; assert y in 'ABCD'
        cats = {p: 'U' if x[p] is None else 'C' if x[p] == y else 'W' for p in ['A','B']}
        for p, v in cats.items(): counts[x['group']][p][v] += 1
        scored.append(dict(review_id=x['review_id'], group=x['group'], identity=x['identity'], **cats))
    summary = dict(status='REVIEWED_SEALED_SCORED', posthoc=True, inference_performed=False,
                   original_budget=8192, evaluation_budget=8192, groups={})
    for g in GROUPS:
        summary['groups'][g] = {}
        for p, name in [('A','semantic_final_choice_v1'),('B','exact_final_line_v1')]:
            cnt = counts[g][p]; assert sum(cnt.values()) == 448
            summary['groups'][g][name] = dict(N=448, **{k:cnt[k] for k in 'CWU'}, ACC=cnt['C']/448)
    lines(out/'scored_records.jsonl', scored); write(out/'summary.json', summary)
    print(json.dumps(summary))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    REMOTE_READ = c.get('remote_read', False)
    {'prepare':prepare, 'score':score}[c['mode']](c)
