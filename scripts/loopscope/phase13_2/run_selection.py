#!/usr/bin/env python3
"""Gate D: outcome-blind analysis of existing calibration H/KL scalars."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

from tflt.loopscope.phase13_2.aggregation import load_inputs, aggregate
from tflt.loopscope.phase13_2.selector import analyze
from plot_selection import plot_all


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n')


def interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0, method='linear')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--figures', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data, meta = load_inputs(args.repo)
    groups = sorted(data)
    ids = set(data[groups[0]]['P0'])
    common = set.intersection(*(set(data[g]['Panswer']) for g in groups))
    expected = {'bbh': 20, 'gpqa_main': 20, 'logiqa2': 256,
                'mmlu_pro': 70, 'combined': 366}
    records, selections, contrasts = [], {}, []

    def consume(bundle, view, positions=None):
        for bench, item in bundle.items():
            for channel, curves in item['channels'].items():
                group, position = channel.split('/')
                if positions and position not in positions:
                    continue
                key = '/'.join((group, view, position, bench))
                if not item['estimable']:
                    selections[key] = {'decision': 'NOT_ESTIMABLE',
                                       'missing_strata': item['missing_strata']}
                    continue
                result = analyze(curves['point'], curves['bootstrap'])
                selections[key] = result
                lo, hi = interval(curves['bootstrap'])
                records.append(dict(group=group, view=view, position=position,
                                    benchmark=bench, n=item['n'], expected=expected[bench],
                                    point=curves['point'], ci_low=lo, ci_high=hi,
                                    decision=result['decision'],
                                    selected_start=result.get('selected_start')))

    def compare(bundle, name, pairs):
        for bench, item in bundle.items():
            if not item['estimable']:
                continue
            for left, right, kind in pairs:
                a, b = item['channels'][left], item['channels'][right]
                delta = b['point'] - a['point']
                lo, hi = interval(b['bootstrap'] - a['bootstrap'])
                contrasts.append(dict(view=name, benchmark=bench, n=item['n'],
                                      contrast_type=kind, left=left, right=right,
                                      definition='right minus left', point=delta,
                                      ci_low=lo, ci_high=hi))

    full = aggregate(data, meta, ids, channels=[(g, 'P0') for g in groups])
    consume(full, 'main')
    for group in groups:
        subset = set(data[group]['Panswer'])
        bundle = aggregate(data, meta, subset,
                           channels=[(group, 'P0'), (group, 'Panswer')])
        consume(bundle, 'main', positions=['Panswer'])
        consume(bundle, 'within_common')
        compare(bundle, 'within_common', [(group+'/P0', group+'/Panswer', 'position')])
    global_bundle = aggregate(data, meta, common,
                              channels=[(g, p) for g in groups for p in ('P0', 'Panswer')])
    consume(global_bundle, 'global_common')
    pairs = [(g+'/P0', g+'/Panswer', 'position') for g in groups]
    for pos in ('P0', 'Panswer'):
        for backend in ('eager', 'sdpa'):
            pairs.append((f'native_{backend}/{pos}', f'fused_{backend}/{pos}', 'linear_policy'))
        for policy in ('native', 'fused'):
            pairs.append((f'{policy}_eager/{pos}', f'{policy}_sdpa/{pos}', 'full_attention_backend'))
    compare(global_bundle, 'global_common', pairs)
    save(args.output/'selections.json', selections)
    save(args.output/'curve_source_data.json', records)
    save(args.output/'paired_contrasts.json', contrasts)
    save(args.output/'coverage.json', meta)
    save(args.output/'membership.json', {'all': sorted(ids), 'global_common': sorted(common),
         'within_common': {g: sorted(data[g]['Panswer']) for g in groups}})
    source_dir = args.figures/'source-data'
    save(source_dir/'curves.json', records)
    save(source_dir/'paired_contrasts.json', contrasts)
    source_dir.mkdir(parents=True, exist_ok=True)
    with (source_dir/'curves.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['group','view','position','benchmark','n','expected','metric',
                         'boundary','mean','pointwise95_low','pointwise95_high'])
        for row in records:
            for metric, boundary in itertools.product(range(2), range(33)):
                writer.writerow([row[k] for k in ('group','view','position','benchmark','n','expected')]
                                + [['H','KL'][metric], boundary, row['point'][metric][boundary],
                                   row['ci_low'][metric][boundary], row['ci_high'][metric][boundary]])
    manifest = plot_all(plain(records), args.figures)
    save(args.output/'figure_manifest.json', manifest)
    save(args.output/'run_metadata.json', dict(
        binding='P13_2_FULLVOCAB_WIDTH4_MACRO_V1', method_version='3.1.0',
        code_commit=subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'], text=True).strip(),
        seed=20261116, replicates=2000, bootstrap_prng='random.Random.randrange',
        candidates=[[s,s+4] for s in range(10,19)],
        aggregation='within-stratum mean; equal strata within bench; equal four benches',
        curve_intervals='pointwise percentile 95%; paired contrasts use identical resampling draws',
        selector_intervals='within-window two-metric one-sided fixed-SE max-t 95%; not across-window',
        target_gold_loaded=False, inference_executed=False, global_common_n=len(common)))
    print(json.dumps({'records':len(records),'common':len(common),'output':str(args.output)}))


if __name__ == '__main__':
    main()
