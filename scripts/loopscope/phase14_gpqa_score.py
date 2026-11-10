#!/usr/bin/env python3
"""Cloud CPU scoring: seal all 1,344 predictions before opening existing gold."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from tflt.loopscope.phase14_gpqa import (GROUPS, GPQA_ID_PREFIX, PROMPT, load_pool,
                                        require, seal_group, write_json)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def distribution(values):
    values = sorted(values)
    require(bool(values), 'empty metric population')
    def quantile(q):
        position = (len(values)-1)*q
        low = int(position)
        high = min(low+1, len(values)-1)
        return values[low] + (values[high]-values[low])*(position-low)
    return {'min': values[0], 'p50': quantile(.5), 'p90': quantile(.9),
            'p95': quantile(.95), 'max': values[-1], 'mean': sum(values)/len(values),
            'sum': sum(values)}


def verify_gold(path, identities):
    """Only call after the aggregate prediction barrier has been persisted."""
    gold_rows = read_jsonl(path)
    require(len(gold_rows) == 448 and len({r['identity'] for r in gold_rows}) == 448,
            'gold mapping must contain 448 unique identities')
    gold = {row['identity']: row for row in gold_rows}
    require(set(gold) == set(identities), 'gold membership differs')
    rng = random.Random(20261008)
    for index, identity in enumerate(identities):
        permutation = list(range(4))
        rng.shuffle(permutation)
        row = gold[identity]
        require(identity == GPQA_ID_PREFIX+str(index), 'gold canonical order differs')
        require(row['option_source_indices'] == permutation
                and row['gold_letter'] == 'ABCD'[permutation.index(0)], 'gold shuffle mapping differs')
        if 'source_index' in row:
            require(row['source_index'] == index, 'gold source index differs')
    return {identity: row['gold_letter'] for identity, row in gold.items()}


def run(roots, gold_path, output, attempt_overrides=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sealed, coverage, costs, raw_metrics = {}, {}, {}, {}
    common = None
    for group in GROUPS:
        root = Path(roots[group])
        manifest = json.loads((root/'run_manifest.json').read_text())
        require(manifest['launch']['group'] == group and manifest['expected'] == 448
                and manifest['target_gold_loaded'] is False, 'run manifest differs')
        pool = load_pool(manifest['launch']['gpqa_pool'])
        rows = read_jsonl(root/'inputs'/'panel.jsonl')
        require(len(rows) == 448, 'prepared input count differs')
        for prepared, original in zip(rows, pool):
            require(all(prepared[k] == original[k] for k in
                ('identity', 'source_index', 'task', 'question', 'choices', 'choice_labels')),
                'prepared input differs from original gold-free pool')
            expected_message = PROMPT.format(question=original['question'], **{
                'choice_'+str(i): choice for i, choice in enumerate(original['choices'])})
            require(prepared['user_message'] == expected_message
                    and prepared['displayed_choice_indices'] == list(range(4)), 'prompt/order differs')
        if common is None:
            common = rows
        else:
            require(rows == common, 'three groups must use identical prepared inputs')
        attempts = (attempt_overrides or {}).get(group, [manifest['launch']['attempt_id']])
        coverage[group], sealed[group] = seal_group(root, group, rows, attempts)
        require(coverage[group]['complete'] and coverage[group]['valid'] == 448,
                'raw coverage incomplete: '+group)
        write_json(output/(group+'_extraction_sealed.json'), {
            'group': group, 'sealed_at': now(), 'records': sealed[group],
            'parser': 'STRICT_LAST_NONEMPTY_LINE_FINAL_ANSWER', 'target_gold_loaded': False})
        raw_metrics[group] = []
        for extraction in sealed[group]:
            record = json.loads(Path(extraction['record']).read_text())
            raw_metrics[group].append({'input_tokens': len(record['input_token_ids']),
                'generated_tokens': record['generated_tokens'], 'truncated': record['truncated'],
                'elapsed_seconds': record['elapsed_seconds']})
        completion = json.loads((root/'global_coverage.json').read_text())
        require(completion['status'] == 'RAW_COMPLETE_448' and completion['group'] == group,
                'group completion missing')
        costs[group] = {'allocated_gpu_hours': completion['allocated_gpu_hours'],
                        'launcher_elapsed_seconds': completion['elapsed_seconds'],
                        'scope': 'launcher_wall_including_preflight_not_platform_queue'}
    barrier = {'status': 'ALL_1344_RAW_AND_EXTRACTIONS_SEALED', 'sealed_at': now(),
        'expected': 1344, 'valid': sum(v['valid'] for v in coverage.values()),
        'groups': coverage, 'target_gold_loaded': False,
        'parser': 'STRICT_LAST_NONEMPTY_LINE_FINAL_ANSWER'}
    write_json(output/'aggregate_barrier.json', barrier)
    # This is the first operation which can open the gold mapping.
    access_time = now()
    gold = verify_gold(gold_path, [r['identity'] for r in common])
    write_json(output/'gold_access.json', {'first_gold_open_started_at': access_time,
        'path': str(gold_path), 'unique_identities': len(gold),
        'original_shuffle_seed': 20261008, 'mapping_verified': True})
    result, scored = {}, []
    for group in GROUPS:
        counts = Counter()
        for row in sealed[group]:
            category = 'U' if row['answer'] is None else ('C' if row['answer'] == gold[row['identity']] else 'W')
            counts[category] += 1
            scored.append({'group_id': group, 'identity': row['identity'],
                'source_index': row['source_index'], 'prediction': row['answer'],
                'gold': gold[row['identity']], 'category': category, 'raw_record': row['record']})
        c, w, u = (counts[key] for key in ('C', 'W', 'U'))
        require(c+w+u == 448, 'scoring denominator differs')
        metrics = raw_metrics[group]
        truncated = sum(r['truncated'] for r in metrics)
        result[group] = {'C': c, 'W': w, 'U': u, 'N': 448, 'C_over_N': c/448,
            'C_plus_U_over_N': (c+u)/448, 'extraction_rate': (c+w)/448,
            'truncated': truncated, 'truncation_rate': truncated/448,
            'input_tokens': distribution([r['input_tokens'] for r in metrics]),
            'generated_tokens': distribution([r['generated_tokens'] for r in metrics]),
            'record_elapsed_seconds': distribution([r['elapsed_seconds'] for r in metrics]),
            'cost': costs[group]}
    write_jsonl(output/'scored_records.jsonl', scored)
    summary = {'status': 'SCORED', 'created_at': now(), 'groups': result,
        'total_records': 1344, 'comparison': 'DESCRIPTIVE_ONLY',
        'uncertainty_bounds': 'unresolved-answer_bounds_not_confidence_intervals',
        'target_gold_loaded': True, 'inference_performed': False}
    write_json(output/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for group in GROUPS:
        parser.add_argument('--'+group.lower()+'-root', type=Path, required=True)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run({group: getattr(args, group.lower()+'_root') for group in GROUPS}, args.gold, args.output)


if __name__ == '__main__':
    main()
