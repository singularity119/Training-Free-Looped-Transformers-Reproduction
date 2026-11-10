#!/usr/bin/env python3
"""Score already sealed Gate I predictions. No extraction or prediction revision."""
import argparse
import csv
import json
from pathlib import Path

VIEWS = {'main': 'prediction', 's2': 's2_predicted_label', 'automatic': 'automatic_prediction'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def keyed(rows, key, name):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result, 'duplicate '+name+': '+str(identity))
        result[identity] = row
    return result


def summarize(outcomes):
    n = len(outcomes)
    require(n > 0, 'empty scoring scope')
    c, w, u = (outcomes.count(label) for label in ('C', 'W', 'U'))
    require(c+w+u == n, 'invalid outcome')
    return dict(N=n, C=c, W=w, U=u, resolved=n-u, ACC=c/n,
                unresolved_lower=c/n, unresolved_upper=(c+u)/n,
                resolved_ACC=c/(n-u) if n != u else None)


def paired(target, reference):
    require(len(target) == len(reference) and target, 'unpaired comparison')
    gain = sum(t == 'C' and r != 'C' for t, r in zip(target, reference))
    loss = sum(t != 'C' and r == 'C' for t, r in zip(target, reference))
    both_correct = sum(t == r == 'C' for t, r in zip(target, reference))
    neither_correct = len(target)-gain-loss-both_correct
    t, r = summarize(target), summarize(reference)
    require(gain-loss == t['C']-r['C'], 'paired gain-loss mismatch')
    return dict(gain=gain, loss=loss, both_correct=both_correct,
                neither_correct=neither_correct, delta_pp=100*(gain-loss)/len(target),
                delta_unresolved_lower_pp=100*(t['C']-r['C']-r['U'])/len(target),
                delta_unresolved_upper_pp=100*(t['C']+t['U']-r['C'])/len(target))


def calculate(predictions, panel, gold, manifest):
    groups = keyed(manifest['groups'], lambda r: r['group_id'], 'group')
    require(len(groups) == 18 and {'Native', 'LoopK2', 'LoopK3'} <= groups.keys(), '18 groups required')
    require(groups['Native']['k'] is None and groups['LoopK2']['k'] == 2
            and groups['LoopK3']['k'] == 3, 'baseline K mismatch')
    require(all(g['k'] in (None, 2, 3) for g in groups.values()), 'unsupported K')
    rows = keyed(panel, lambda r: r['identity'], 'panel identity')
    require(rows, 'empty panel')
    domains = sorted({r['category'] for r in panel})
    require(len(domains) == 14, '14 domains required')
    predicted = keyed(predictions, lambda r: (r['group_id'], r['identity']), 'prediction')
    expected = {(g, i) for g in groups for i in rows}
    require(set(predicted) == expected,
            'prediction coverage mismatch: missing=%d extra=%d' %
            (len(expected-set(predicted)), len(set(predicted)-expected)))
    answers = keyed(gold, lambda r: r['identity'], 'gold identity')
    require(rows.keys() <= answers.keys(), 'gold missing panel identities')
    labels, gold_labels = {}, {}
    for identity, row in rows.items():
        choices = row['choices']
        actual = row['choice_labels']
        require(2 <= len(choices) <= 26 and actual == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(choices)]),
                'invalid actual option range: '+str(identity))
        index = answers[identity]['answer_index']
        require(type(index) is int and 0 <= index < len(actual), 'invalid gold index: '+str(identity))
        labels[identity], gold_labels[identity] = actual, actual[index]
    per_question, outcomes = [], {view: {} for view in VIEWS}
    for group in groups:
        for identity, row in rows.items():
            record = predicted[group, identity]
            result = dict(group_id=group, identity=identity, category=row['category'],
                          source_index=row.get('source_index'), question_id=row.get('question_id'),
                          choice_labels=''.join(labels[identity]), gold_label=gold_labels[identity])
            for view, field in VIEWS.items():
                require(field in record, 'missing sealed prediction field: '+field)
                label = record[field]
                require(label is None or label in labels[identity],
                        'invalid sealed label in '+field+': '+str((group, identity, label)))
                outcome = 'U' if label is None else ('C' if label == gold_labels[identity] else 'W')
                outcomes[view][group, identity] = outcome
                result[field], result[view+'_outcome'] = label, outcome
            result['main_differs_from_automatic'] = record['prediction'] != record['automatic_prediction']
            per_question.append(result)
    scopes = [('overall', list(rows))] + [(d, [i for i, r in rows.items() if r['category'] == d]) for d in domains]
    tables = {}
    for view, values in outcomes.items():
        summary, comparisons = [], []
        for scope, identities in scopes:
            for group, config in groups.items():
                target = [values[group, i] for i in identities]
                metric = dict(view=view, scope=scope, group_id=group, **summarize(target))
                same_k = None if config['k'] is None else 'LoopK'+str(config['k'])
                metric['same_k_reference'] = same_k
                for kind, reference in [('Native', 'Native'), ('same_k', same_k)]:
                    if reference is None:
                        for key in paired(target, target):
                            metric[kind+'_'+key] = None
                        continue
                    comparison = paired(target, [values[reference, i] for i in identities])
                    metric.update({kind+'_'+key: value for key, value in comparison.items()})
                    comparisons.append(dict(view=view, scope=scope, group_id=group,
                        reference=reference, comparison=kind, N=len(identities), **comparison))
                summary.append(metric)
        macro = []
        for group, config in groups.items():
            domain_rows = [r for r in summary if r['group_id'] == group and r['scope'] != 'overall']
            macro.append(dict(view=view, group_id=group, domains=len(domains),
                macro_ACC=sum(r['ACC'] for r in domain_rows)/len(domains),
                macro_unresolved_lower=sum(r['unresolved_lower'] for r in domain_rows)/len(domains),
                macro_unresolved_upper=sum(r['unresolved_upper'] for r in domain_rows)/len(domains),
                macro_deltaNative_pp=sum(r['Native_delta_pp'] for r in domain_rows)/len(domains),
                same_k_reference=domain_rows[0]['same_k_reference'],
                macro_deltaSameK_pp=None if config['k'] is None else
                    sum(r['same_k_delta_pp'] for r in domain_rows)/len(domains)))
        tables[view] = dict(overall=[r for r in summary if r['scope'] == 'overall'],
                            domains=[r for r in summary if r['scope'] != 'overall'],
                            paired=comparisons, macro=macro)
    return dict(tables=tables, per_question=per_question,
                coverage=dict(panel_N=len(rows), domains=domains, groups=list(groups),
                    expected_predictions=len(expected), observed_predictions=len(predicted),
                    gold_extra_identities=len(answers.keys()-rows.keys()),
                    primary='main micro ACC=C/N', predictions_modified=False,
                    main_differs_from_automatic=sum(r['main_differs_from_automatic'] for r in per_question)))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(result):
    coverage, tables = result['coverage'], result['tables']
    lines = ['# MMLU-Pro 各域10%十八配置评分', '',
        f"共同题集 N={coverage['panel_N']}，14 域，18 组，共 {coverage['observed_predictions']} 条封存预测。", '',
        '主评分采用明确最终选择 v1，S2 与纯自动结果分别保存为独立附表。此脚本只关联既有预测与 gold，不进行答案提取或改判。', '',
        '主指标为 micro ACC=C/N；未决 U 保留分母。上下界 [C/N,(C+U)/N] 仅反映未决答案可能正确与否，并非置信区间。配对 gain/loss 将 U 视为未判对；delta 均为百分点。同 K 基线分别为 LoopK2 或 LoopK3，Native 无同 K 比较。', '',
        '## 主结果', '', '| 配置 | N | C | W | U | ACC% | 未决上界% | ΔNative pp | 同K基线 | Δ同K pp | gain/loss对Native | gain/loss对同K |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|']
    for r in tables['main']['overall']:
        sk = '—' if r['same_k_reference'] is None else f"{r['same_k_delta_pp']:+.3f}"
        pair = '—' if r['same_k_reference'] is None else f"{r['same_k_gain']}/{r['same_k_loss']}"
        lines.append(f"| {r['group_id']} | {r['N']} | {r['C']} | {r['W']} | {r['U']} | {100*r['ACC']:.3f} | {100*r['unresolved_upper']:.3f} | {r['Native_delta_pp']:+.3f} | {r['same_k_reference'] or '—'} | {sk} | {r['Native_gain']}/{r['Native_loss']} | {pair} |")
    lines += ['', '## 各域主结果', '',
              '下表 ACC 与 ΔNative 均为百分数/百分点；完整 C/W/U、未决界限、同 K 差值及配对计数见 main_domains.csv。', '',
              '| 域 | 配置 | n | C | W | U | ACC% | ΔNative pp | Δ同K pp |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in tables['main']['domains']:
        sk = '—' if r['same_k_reference'] is None else f"{r['same_k_delta_pp']:+.3f}"
        lines.append(f"| {r['scope']} | {r['group_id']} | {r['N']} | {r['C']} | {r['W']} | {r['U']} | {100*r['ACC']:.3f} | {r['Native_delta_pp']:+.3f} | {sk} |")
    lines += ['', '## 解释边界与产物', '',
        '- main_macro.csv 为14域等权宏平均辅助视图；总体结论使用 micro。未新增显著性检验或统计 family。',
        '- s2_*.csv 与 automatic_*.csv 分别保存旧 S2 和纯自动敏感性结果，均保持共同固定 N。',
        f"- 主预测与纯自动标签不同的记录共 {coverage['main_differs_from_automatic']} 条；具体差异见 per_question.csv。该计数不等同于人工复核总量。",
        '- 每个视图的 paired.csv 同时给出未决最坏方向差值界限；这不是置信区间。',
        '- 此为历史已涉及基准的抽样分析，不称全新未见确认集；不与 GPQA 汇总，不称相对历史 D7 的直接同题提升。',
        '- 模型 OSS 副本 revision 保留 UNVERIFIED_OSS_COPY。抽样来源、盲复核范围、原始推理覆盖、截断/token/资源成本与任务证据应结合执行报告阅读；本评分脚本不据封存预测推断这些事实。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions', 'panel', 'gold', 'manifest', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = calculate(read_jsonl(args.predictions), read_jsonl(args.panel), read_jsonl(args.gold),
                       json.loads(args.manifest.read_text(encoding='utf-8')))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for view, tables in result['tables'].items():
        for name, rows in tables.items():
            write_csv(args.output_dir / (view+'_'+name+'.csv'), rows)
    write_csv(args.output_dir / 'per_question.csv', result['per_question'])
    with (args.output_dir / 'coverage.json').open('x', encoding='utf-8') as stream:
        json.dump(result['coverage'], stream, ensure_ascii=False, indent=2)
    with (args.output_dir / 'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write(report(result))
    print(json.dumps(result['coverage'], ensure_ascii=False))


if __name__ == '__main__':
    main()
