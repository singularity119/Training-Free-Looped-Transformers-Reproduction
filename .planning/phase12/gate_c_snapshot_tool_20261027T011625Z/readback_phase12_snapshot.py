#!/usr/bin/env python3
"""Copy complete Phase12 records from live files to a fresh, closed snapshot.

Uses only the standard library. Never stops workers or opens their files for
writing. Snapshots may be partial; they are not a phase seal or a stop approval.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

CELLS = ('native', 'loop_k2', 'current_t_k2_l05', 'loop_k3', 'fixed_t0_k3_l09')
BENCHMARKS = ('logiqa2', 'math500', 'bbh')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(record, inputs, rank):
    require(not {'gold', 'target', 'correct', 'score'}.intersection(record), 'outcome field in raw record')
    index, cell = record.get('canonical_index'), record.get('cell_key')
    require(type(index) is int and 0 <= index < len(inputs) and cell in CELLS, 'record outside frozen population')
    require(record.get('identity') == inputs[index]['identity'], 'record identity differs from input')
    require(record.get('rank') == rank and (index * 5 + CELLS.index(cell)) % 16 == rank,
            'record rank differs from frozen assignment')
    require(record.get('status') == 'OK' and isinstance(record.get('raw_completion'), str)
            and isinstance(record.get('extraction'), dict)
            and isinstance(record.get('generated_token_ids'), list), 'record is not a complete successful acquisition')
    return index, cell


def snapshot(run_root, snapshot_root, inputs_dir, ranks):
    inputs = []
    for bench in BENCHMARKS:
        with (Path(inputs_dir) / (bench + '.jsonl')).open() as stream:
            inputs.extend(json.loads(line) for line in stream if line.strip())
    require(inputs and len({r['identity'] for r in inputs}) == len(inputs), 'input identity collision or empty input')
    require(ranks and len(set(ranks)) == len(ranks) and all(0 <= rank < 16 for rank in ranks), 'invalid ranks')
    source_root, output = Path(run_root).resolve(), Path(snapshot_root).resolve()
    require(output != source_root and source_root not in output.parents,
            'snapshot must be a fresh sibling, outside live run root')
    output.mkdir(parents=True, exist_ok=False)
    reports, all_pairs, by_bench_cell = [], set(), Counter()
    for rank in ranks:
        source = source_root / 'runs' / ('worker-%02d' % rank) / 'records.jsonl'
        target = output / ('worker-%02d.jsonl' % rank)
        if not source.exists():
            reports.append({'rank': rank, 'source_missing': True, 'successful_records': 0})
            continue
        pairs, failed, incomplete_bytes, count, generated_tokens = [], 0, 0, 0, 0
        with source.open('rb') as reader:
            # Freeze an initial byte boundary so concurrent appends cannot extend this snapshot.
            limit = source.stat().st_size
            remaining = limit
            with target.open('xb') as writer:
                while remaining:
                    line = reader.readline(remaining)
                    require(line, 'source became shorter during snapshot')
                    remaining -= len(line)
                    if not line.endswith(b'\n'):
                        incomplete_bytes = len(line)
                        break
                    record = json.loads(line)
                    if record.get('status') != 'OK':
                        require(record.get('status') == 'ENGINEERING_FAILED', 'unknown acquisition status')
                        failed += 1
                        continue
                    pair = validate(record, inputs, rank)
                    require(pair not in all_pairs, 'duplicate successful pair')
                    all_pairs.add(pair)
                    pairs.append(pair)
                    writer.write(line)
                    count += 1
                    generated_tokens += len(record['generated_token_ids'])
                    by_bench_cell[(inputs[pair[0]]['benchmark'], pair[1])] += 1
        # The new file is now closed. Independently reopen and validate exact records/order.
        reread_pairs = []
        with target.open('rb') as stream:
            for line in stream:
                require(line.endswith(b'\n'), 'snapshot has partial record')
                reread_pairs.append(validate(json.loads(line), inputs, rank))
        require(reread_pairs == pairs, 'snapshot readback identity/order differs')
        reports.append({'rank': rank, 'source_missing': False, 'source_bytes_at_start': limit,
            'snapshot_file': target.name, 'snapshot_bytes': target.stat().st_size,
            'successful_records': count, 'generated_tokens': generated_tokens,
            'engineering_failures_excluded': failed, 'partial_tail_bytes_excluded': incomplete_bytes,
            'same_filesystem_reopen_validation': True})
    manifest = {'schema': 'loopscope.phase12.partial_snapshot.v1',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'source_run': str(source_root),
        'ranks': ranks, 'workers': reports, 'successful_records': len(all_pairs),
        'counts': [{'benchmark': bench, 'cell_key': cell, 'count': by_bench_cell[(bench, cell)]}
                   for bench in BENCHMARKS for cell in CELLS],
        'successful_pairs': [{'canonical_index': i, 'cell_key': c} for i, c in sorted(all_pairs)],
        'target_gold_loaded': False, 'live_files_modified': False,
        'snapshot_files_closed': True, 'independent_oss_readback_verified': False,
        'stop_authorized': False,
        'note': 'Must independently read snapshot objects from OSS before relying on this as durable backup. '
                'New records produced after each captured byte boundary are outside this snapshot.'}
    with (output / 'manifest.json').open('x') as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--snapshot-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, required=True)
    parser.add_argument('--ranks', nargs='+', type=int, required=True)
    args = parser.parse_args()
    result = snapshot(args.run_root, args.snapshot_root, args.inputs_dir, args.ranks)
    print(json.dumps({'successful_records': result['successful_records'],
                      'manifest': str(args.snapshot_root / 'manifest.json'),
                      'independent_oss_readback_verified': False}))


if __name__ == '__main__':
    main()
