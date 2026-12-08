#!/usr/bin/env python3
"""CPU-only scoring of the complete, already sealed Phase13 SFA first round.

No extraction or model execution occurs here. Prediction parsing/token checks and
semantic review are upstream responsibilities. The history input is the verified
per-question comparison export, not an aggregate accuracy table.
"""
from __future__ import annotations
import argparse
import collections
import csv
import datetime
import itertools
import json
import math
from pathlib import Path

BENCH_N = {'GPQA': 448, 'MMLU-Pro': 1203, 'LogiQA': 256, 'BBH': 256}
POLICIES = ('fixed_t0', 'current_t')
LAMBDAS = (0.1, 0.5, 0.9, 1.0)
BBH_TASKS = ('logical_deduction_five_objects', 'tracking_shuffled_objects_five_objects',
             'boolean_expressions', 'date_understanding')
OUTCOMES = 'CWU'
TOTAL = sum(BENCH_N.values()) * 16

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def cell_key(row):
    return row['bench'], row['policy'], int(row['m']), float(row['lambda'])

def cell_name(key):
    b, p, m, lam = key
    return f'SFA_{p}_m{m}_lambda{lam:.1f}'

def svd_name(policy, lam):
    if lam == 1.0:
        return None
    if policy == 'current_t' and lam == 0.5:
        return 'C2'
    return f'K2_{policy}_lambda{lam:.1f}'

def expected_cells():
    return list(itertools.product(BENCH_N, POLICIES, (1, 2), LAMBDAS))

def validate_inputs(predictions, history, seal):
    """Complete coverage and same-question checks; must finish before gold opens."""
    require(seal.get('gold_read') is False, 'seal must state gold_read=false')
    require(seal.get('rows') == TOTAL, f'seal must contain {TOTAL} rows')
    require(len(predictions) == TOTAL, f'predictions must contain {TOTAL} rows')
    cells = collections.defaultdict(dict)
    for row in predictions:
        for field in ('bench', 'policy', 'm', 'lambda', 'identity', 'prediction', 'task', 'raw_path'):
            require(field in row, f'prediction missing {field}')
        key = cell_key(row)
        require(key in expected_cells(), f'unexpected cell {key}')
        require(row['prediction'] is None or isinstance(row['prediction'], str) and bool(row['prediction']),
                'prediction must be a nonempty string or null')
        require(isinstance(row['raw_path'], str) and bool(row['raw_path']), 'raw_path required')
        require(row['identity'] not in cells[key], f'duplicate prediction {key}/{row["identity"]}')
        cells[key][row['identity']] = row
    require(set(cells) == set(expected_cells()), '64-cell coverage incomplete')
    hist = collections.defaultdict(dict)
    for row in history:
        b, g, identity = row['bench'], row['group_id'], row['identity']
        require(b in BENCH_N, f'unexpected history bench {b}')
        require(identity not in hist[b, g], f'duplicate history {b}/{g}/{identity}')
        require(row['outcome'] in OUTCOMES, 'invalid history outcome')
        require((row['prediction'] is None) == (row['outcome'] == 'U'), 'history U/prediction conflict')
        hist[b, g][identity] = row
    panels = {}
    for b, n in BENCH_N.items():
        panels[b] = set(hist[b, 'Native'])
        require(len(panels[b]) == n, f'history Native panel mismatch {b}')
        refs = {'Native', 'LoopK2'} | {svd_name(p, l) for p in POLICIES for l in LAMBDAS if l != 1.0}
        for ref in refs:
            require(set(hist[b, ref]) == panels[b], f'history identity mismatch {b}/{ref}')
        for key in [k for k in cells if k[0] == b]:
            require(set(cells[key]) == panels[b], f'new/history identity mismatch {key}')
            if b == 'BBH':
                counts = collections.Counter(x['task'] for x in cells[key].values())
                require(counts == {task: 64 for task in BBH_TASKS}, f'BBH four-task panel mismatch {key}')
    # Task attribution must also remain fixed across new configurations.
    for b in BENCH_N:
        baseline = cells[b, 'fixed_t0', 1, 0.1]
        for key in [k for k in cells if k[0] == b]:
            require(all(x['task'] == baseline[i]['task'] for i, x in cells[key].items()),
                    f'task attribution changed {key}')
    return cells, hist, panels

def outcome(prediction, gold):
    return 'U' if prediction is None else 'C' if prediction == gold else 'W'

def pair_stats(target, reference):
    require(set(target) == set(reference), 'paired identity mismatch')
    n = len(target)
    require(n > 0, 'empty paired panel')
    matrix = collections.Counter((target[i], reference[i]) for i in target)
    require(all(t in OUTCOMES and r in OUTCOMES for t, r in matrix), 'invalid paired outcome')
    gain = sum(target[i] == 'C' and reference[i] != 'C' for i in target)
    loss = sum(target[i] != 'C' and reference[i] == 'C' for i in target)
    result = dict(N=n, gain=gain, loss=loss, net=gain-loss, delta_pp=100*(gain-loss)/n)
    result.update({f'target_{t}_reference_{r}': matrix[t, r] for t in OUTCOMES for r in OUTCOMES})
    return result

def timing_stats(rows):
    result = {}
    for field in ('direction_fit_count', 'direction_fit_ms', 'elapsed_seconds'):
        values = [r[field] for r in rows if r.get(field) is not None]
        require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                    math.isfinite(v) and v >= 0 for v in values), f'invalid timing field {field}')
        result[field + '_observed_rows'] = len(values)
        # Partial totals are not presented as a complete cell's timing.
        result[field + '_sum'] = sum(values) if len(values) == len(rows) else None
        result[field + '_mean'] = sum(values)/len(rows) if len(values) == len(rows) else None
    for field in ('device', 'direction_timing_method'):
        result[field] = '; '.join(sorted({str(r[field]) for r in rows if r.get(field) is not None})) or None
    return result

def write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(predictions_path, history_path, gold_path, output_path):
    predictions_path, history_path, gold_path, output_path = map(Path, (predictions_path, history_path, gold_path, output_path))
    seal_path = predictions_path.parent / 'seal.json'
    seal = json.loads(seal_path.read_text())
    predictions = read_jsonl(predictions_path)
    history = read_jsonl(history_path)
    cells, hist, panels = validate_inputs(predictions, history, seal)
    require(not output_path.exists(), 'output must be a new directory')
    # First gold access happens only after all 64 cells pass the fixed-panel checks.
    gold_opened_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    gold_rows = read_jsonl(gold_path)
    gold = {}
    for row in gold_rows:
        key = row['bench'], row['identity']
        require(key not in gold, f'duplicate gold {key}')
        require(isinstance(row['gold'], str) and bool(row['gold']), 'gold must be a nonempty string')
        gold[key] = row['gold']
    require(set(gold) == {(b, i) for b, ids in panels.items() for i in ids}, 'gold panel mismatch')
    # Confirm the selected historical scorer outcomes use this same answer join.
    for (b, g), hs in hist.items():
        for i, row in hs.items():
            require((b, i) in gold, f'extra history identity {b}/{g}/{i}')
            require(outcome(row['prediction'], gold[b, i]) == row['outcome'], f'history gold mismatch {b}/{g}/{i}')
    scored, summaries, pairs, subtask_rows, timing = {}, [], [], [], []
    for key in expected_cells():
        b, policy, m, lam = key
        rs = list(cells[key].values())
        scored[key] = {r['identity']: outcome(r['prediction'], gold[b, r['identity']]) for r in rs}
        counts = collections.Counter(scored[key].values())
        n = BENCH_N[b]
        summary = dict(bench=b, configuration=cell_name(key), policy=policy, m=m, **{'lambda': lam},
                       N=n, C=counts['C'], W=counts['W'], U=counts['U'], ACC=counts['C']/n,
                       ACC_pct=100*counts['C']/n, delta_Native_pp=None, delta_LoopK2_pp=None,
                       svd_reference=svd_name(policy, lam), delta_SVD_pp=None)
        for label, reference in [('Native', 'Native'), ('LoopK2', 'LoopK2'), ('SVD', svd_name(policy, lam))]:
            if reference is None:
                stats = {k: None for k in pair_stats(scored[key], scored[key])}
                pairs.append(dict(bench=b, comparison='historical_'+label, target=cell_name(key),
                                  reference=None, status='NA_no_same_strength_SVD', **stats))
                continue
            stats = pair_stats(scored[key], {i: r['outcome'] for i, r in hist[b, reference].items()})
            summary['delta_'+label+'_pp'] = stats['delta_pp']
            pairs.append(dict(bench=b, comparison='historical_'+label, target=cell_name(key),
                              reference=reference, status='available', **stats))
        if b == 'BBH':
            subacc = []
            for task in BBH_TASKS:
                subset = [r for r in rs if r['task'] == task]
                c = collections.Counter(scored[key][r['identity']] for r in subset)
                subtask_rows.append(dict(bench=b, configuration=cell_name(key), task=task, N=64,
                                         C=c['C'], W=c['W'], U=c['U'], ACC=c['C']/64))
                subacc.append(c['C']/64)
            require(sum(subacc)/4 == summary['ACC'], 'BBH macro/micro closure failed')
        summaries.append(summary)
        timing.append(dict(bench=b, configuration=cell_name(key), N=n, **timing_stats(rs)))
    for b in BENCH_N:
        for policy, lam in itertools.product(POLICIES, LAMBDAS):
            target, ref = (b, policy, 2, lam), (b, policy, 1, lam)
            pairs.append(dict(bench=b, comparison='m2_minus_m1', target=cell_name(target), reference=cell_name(ref),
                              status='available', **pair_stats(scored[target], scored[ref])))
        for m, lam in itertools.product((1, 2), LAMBDAS):
            target, ref = (b, 'current_t', m, lam), (b, 'fixed_t0', m, lam)
            pairs.append(dict(bench=b, comparison='current_t_minus_fixed_t0', target=cell_name(target), reference=cell_name(ref),
                              status='available', **pair_stats(scored[target], scored[ref])))
    per_question = []
    for key in expected_cells():
        for i, r in cells[key].items():
            per_question.append(dict(bench=key[0], configuration=cell_name(key), policy=key[1], m=key[2],
                                     **{'lambda': key[3]}, identity=i, task=r['task'], raw_path=r['raw_path'],
                                     prediction=r['prediction'], gold=gold[key[0], i], outcome=scored[key][i]))
    output_path.mkdir(parents=True)
    for filename, rows in [('summary.csv', summaries), ('paired.csv', pairs), ('per_question.csv', per_question),
                           ('bbh_subtasks.csv', subtask_rows), ('timing.csv', timing)]:
        write_csv(output_path/filename, rows)
    audit = dict(predictions=str(predictions_path.resolve()), history=str(history_path.resolve()),
                 gold=str(gold_path.resolve()), seal=str(seal_path.resolve()), gold_opened_at=gold_opened_at,
                 rows=len(predictions), cells=len(cells), paired_rows=len(pairs), panel_counts=BENCH_N,
                 scope='CPU scoring only; upstream parser and token verification remain separate evidence',
                 lambda_1_same_strength_SVD='NA', selection='post-hoc maximum is exploratory',
                 policy_comparison='current_t vs fixed_t0 includes t0 intervention difference',
                 timing='Only supplied observations aggregated; elapsed_seconds is per-record elapsed, not job wall-clock; missing totals are NA')
    (output_path/'scoring_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
    lines = ['# SFA 首轮四bench封存评分', '',
             '固定全题分母，ACC=C/N；U保留分母。两策略差包含t0是否施加干预。λ=1无同强度SVD对照，记NA。事后最高仅作探索性描述。',
             '汇总64格；配对结果含gain/loss与目标×参照C/W/U三乘三计数。BBH为四子任务等权macro，各64题时等于micro。', '',
             '|bench|配置|C/N|W|U|ACC%|ΔNative pp|ΔLoopK2 pp|Δ同策略同λ SVD pp|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        d = lambda v: 'NA' if v is None else f'{v:+.3f}'
        lines.append(f"|{r['bench']}|{r['configuration']}|{r['C']}/{r['N']}|{r['W']}|{r['U']}|{r['ACC_pct']:.3f}|{d(r['delta_Native_pp'])}|{d(r['delta_LoopK2_pp'])}|{d(r['delta_SVD_pp'])}|")
    lines += ['', '耗时见timing.csv：缺失记NA，不倒推；elapsed_seconds为逐条耗时汇总，不等于并发作业墙钟时间。设备和取方向计时口径仅记录输入明确提供的值。',
              '此为评分执行结果，不构成规划Gate验收。']
    (output_path/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return audit

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions', 'history', 'gold', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.predictions, args.history, args.gold, args.output), ensure_ascii=False))

if __name__ == '__main__':
    main()
