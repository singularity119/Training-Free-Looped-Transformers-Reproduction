"""Local Gate E seal/score/report; score is the only command allowed to read gold."""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = next(p for p in ROOT.parents if (p / 'src/tflt').is_dir())
sys.path.insert(0, str(REPO / 'src'))
from tflt.loopscope.phase13_2.evaluation_scoring import answer_options, resolve_reviews, score_sealed


def read(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def dump(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def write_rows(path, rows):
    with Path(path).open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def context(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    m = json.loads(manifest_path.read_text())
    w, = m['windows']
    assert m['model'] in ('gemma-4-E4B-it', 'gemma-4-12B-it')
    shared = json.loads((ROOT / 'seven.json').read_text())
    assert w['configurations'] == [dict(c, window=w['window'] if c['k'] else None) for c in shared]
    assert w['total_pairs'] == 15001 and w['population'] == 2143
    panel_path = manifest_path.parent / m.get('panel_relative', 'formal.jsonl')
    panel = read(panel_path)
    assert len(panel) == len({r['identity'] for r in panel}) == w['population']
    assert Counter(r['benchmark'] for r in panel) == m['counts']
    expected = {(c['name'], p['identity']) for c in w['configurations'] for p in panel}
    assert len(expected) == w['total_pairs']
    return m, w, panel, expected


def check_predictions(predictions, panel, expected):
    keys = [(r['config_name'], r['identity']) for r in predictions]
    assert len(keys) == len(set(keys)) and set(keys) == expected
    by_id = {p['identity']: p for p in panel}
    for r in predictions:
        p = by_id[r['identity']]
        assert r['benchmark'] == p['benchmark'] and r['task'] == p['task']
        assert r['prediction'] is None or r['prediction'] in answer_options(p)[1]


def seal(args):
    m, w, panel, expected = context(args.manifest)
    out = args.results
    pending = read(out / 'predictions_pending.jsonl')
    reviews = read(out / 'anonymous_review.jsonl')
    by_id = {r['review_id']: r for r in reviews}
    assert len(by_id) == len(reviews)
    decisions = {}
    for path in args.decisions:
        part = json.loads(path.read_text())
        assert not (set(part) & set(decisions)), 'duplicate review decision'
        decisions.update(part)
    assert set(decisions) == set(by_id), 'all and only pending reviews required'
    for key, decision in decisions.items():
        evidence = decision['evidence']
        match = re.fullmatch(r'chars\[(\d+):(\d+)\]: ([\s\S]*)', evidence)
        assert match, (key, 'exact character-range evidence required')
        start, end = int(match[1]), int(match[2])
        text = by_id[key]['text']
        if not text:
            assert start == end == 0 and match[3] == '' and decision['prediction'] is None
        else:
            assert 0 <= start < end <= len(text) and text[start:end] == match[3]
    predictions = resolve_reviews(pending, reviews, decisions)
    check_predictions(predictions, panel, expected)
    assert all(not r['needs_review'] for r in predictions)
    write_rows(out / 'predictions_sealed.jsonl', predictions)
    dump(out / 'review_decisions.json', decisions)
    dump(out / 'seal.json', dict(model=m['model'], window=w['name'], rows=len(predictions),
         manifest=str(args.manifest.resolve()), parsers=m['parsers'], gold_read=False,
         semantic_reviews=len(reviews), pending_reviews=0,
         prediction_file='predictions_sealed.jsonl', sealed_at=datetime.now(timezone.utc).isoformat()))


def join_gold(panel, paths):
    gold = {}
    for benchmark in {p['benchmark'] for p in panel}:
        rows = read(paths[benchmark])
        gm = {r['identity']: r for r in rows}
        assert len(gm) == len(rows)
        if benchmark == 'gpqa_main':
            rng = random.Random(20261008)
            for r in sorted(rows, key=lambda r: int(r['identity'].rsplit(':', 1)[1])):
                order = list(range(4)); rng.shuffle(order)
                assert r['option_source_indices'] == order
                assert r['gold_letter'] == 'ABCD'[order.index(0)]
        for p in (p for p in panel if p['benchmark'] == benchmark):
            g = gm[p['identity']]
            options, domain = answer_options(p)
            if benchmark == 'mmlu_pro':
                value = chr(65 + g['answer_index'])
            elif benchmark == 'gpqa_main':
                value = g['gold_letter']
            else:
                value = g['target']
                if re.fullmatch(r'\([A-Z]\)', value):
                    value = value[1:-1]
                elif benchmark == 'bbh' and p['task'] == 'boolean_expressions':
                    assert value.casefold() in ['true', 'false']
                    value = value.capitalize()
                elif value not in domain:
                    matches = [o['label'] for o in options if o['text'] == value]
                    assert len(matches) == 1
                    value = matches[0]
            assert value in domain
            gold[p['identity']] = value
    assert set(gold) == {p['identity'] for p in panel}
    return gold


def score(args):
    m, w, panel, expected = context(args.manifest)
    out = args.results
    sealed = json.loads((out / 'seal.json').read_text())
    predictions = read(out / sealed['prediction_file'])
    check_predictions(predictions, panel, expected)
    assert sealed['rows'] == len(predictions) and sealed['pending_reviews'] == 0
    assert sealed['model'] == m['model'] and sealed['window'] == w['name']
    assert sealed['parsers'] == m['parsers'] and sealed['gold_read'] is False
    assert all(not p['needs_review'] for p in predictions)
    now = datetime.now(timezone.utc).isoformat()
    assert sealed['sealed_at'] < now
    # The path map contains filenames only. Gold files are opened after the seal checks and access marker.
    paths = json.loads(args.gold_sources.read_text())
    dump(out / 'gold_access_started.json', dict(gold_read_at=now, sealed_at=sealed['sealed_at'], sources=paths))
    gold = join_gold(panel, paths)
    dump(out / 'gold_mapping.json', gold)
    dump(out / 'gold_join.json', dict(gold_read_at=now, sealed_at=sealed['sealed_at'], sources=paths,
                                    selected_identities=len(gold), gpqa_shuffle_replayed=True))
    rows, summaries = score_sealed(predictions, gold, w['configurations'])
    scores = out / 'scores'
    scores.mkdir(exist_ok=False)
    for name, records in [('per_question', rows), ('summary', summaries)]:
        write_rows(scores / (name + '.jsonl'), records)
        with (scores / (name + '.csv')).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader(); writer.writerows(records)


def report(args):
    m, w, panel, expected = context(args.manifest)
    out = args.results
    rows = read(out / 'scores/per_question.jsonl')
    summaries = read(out / 'scores/summary.jsonl')
    check_predictions(rows, panel, expected)
    lookup = {(s['config_name'], s['scope']): s for s in summaries}
    assert len(lookup) == len(summaries)
    configs = {c['name']: c for c in w['configurations']}
    scopes = {'overall_micro', *m['counts'], *(p['task'] for p in panel if p['benchmark'] == 'bbh')}
    assert set(lookup) == {(name, scope) for name in configs for scope in scopes}
    for s in summaries:
        subset = [r for r in rows if r['config_name'] == s['config_name'] and
                  (s['scope'] == 'overall_micro' or s['scope'] in (r['benchmark'], r['task']))]
        counts = Counter(r['outcome'] for r in subset)
        assert set(counts) <= {'C', 'W', 'U'}
        assert s['n'] == len(subset) and all(s[k] == counts[k] for k in ('C', 'W', 'U'))
        assert abs(s['accuracy'] - 100 * counts['C'] / len(subset)) < 1e-10
        assert abs(s['delta_native_pp'] - (s['accuracy'] - lookup['Native', s['scope']]['accuracy'])) < 1e-10
        k = configs[s['config_name']]['k']
        if k:
            assert abs(s['delta_same_K_loop_pp'] - (s['accuracy'] - lookup[f'LoopK{k}', s['scope']]['accuracy'])) < 1e-10
    # Evidence is explicitly supplied from the actual attempt, never hardcoded as successful.
    evidence = {str(p.resolve()): json.loads(p.read_text()) for p in [args.receipt, *args.runtime_evidence]}
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    dump(destination / 'runtime_evidence.json', evidence)
    dump(destination / 'score_verification.json', dict(status='SAVED_RESULTS_RECOUNT_VALIDATED', pairs=len(rows),
         groups=len(configs), counts=m['counts'], summary_rows=len(summaries)))
    import shutil
    for name in ('per_question.csv', 'per_question.jsonl', 'summary.csv', 'summary.jsonl'):
        shutil.copyfile(out / 'scores' / name, destination / name)
    for name in ('seal.json', 'gold_join.json', 'predictions_sealed.jsonl', 'review_decisions.json', 'coverage.json'):
        shutil.copyfile(out / name, destination / name)
    shutil.copyfile(args.manifest, destination / 'manifest.json')
    main_rows = main_table(lookup, configs, m['counts'])
    with (destination / 'main.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(main_rows[0]))
        writer.writeheader()
        writer.writerows(main_rows)
    columns = list(main_rows[0])
    lines = [f"# {m['model']} Gate E {w['window']}", "",
             "|" + "|".join(columns) + "|", "|" + "|".join("---" for _ in columns) + "|"]
    for row in main_rows:
        values = [row[key] for key in columns]
        lines.append("|" + "|".join("—" if x is None else f"{x:.3f}" if isinstance(x,float) else str(x) for x in values) + "|")
    (destination / 'REPORT.md').write_text("\n".join(lines) + "\n")


def main_table(lookup, configs, counts):
    result = []
    means = {}
    for name, cfg in configs.items():
        row = {"config":name}
        for bench, n in counts.items():
            item = lookup[name, bench]
            assert item["n"] == n == item["C"] + item["W"] + item["U"]
            row.update({f"{bench}_{key}":item[key] for key in ("C","n","U","accuracy")})
        means[name] = sum(row[f"{bench}_accuracy"] for bench in counts) / 4
        row["Mean4"] = means[name]
        row["delta_native_pp"] = means[name] - means["Native"]
        row["delta_same_K_loop_pp"] = (means[name] - means[f"LoopK{cfg['k']}"]
                                       if cfg["policy"] not in ("native","loop") else None)
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'runtime/inputs/manifest.json')
    parser.add_argument('--results', type=Path, default=ROOT / 'results_v1')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('seal'); p.add_argument('--decisions', type=Path, nargs='*', default=[]); p.set_defaults(run=seal)
    p = sub.add_parser('score'); p.add_argument('--gold-sources', type=Path, required=True); p.set_defaults(run=score)
    p = sub.add_parser('report'); p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--runtime-evidence', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True); p.set_defaults(run=report)
    args = parser.parse_args(); args.run(args)
    print(json.dumps({'command': args.command, 'status': 'COMPLETE'}))

if __name__ == '__main__':
    main()
