#!/usr/bin/env python3
"""Gold-free recovery admission and cross-attempt acquisition closure."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tflt.loopscope.phase12_pipeline import (CELLS, load_inputs, selected_cells, merge_and_seal,
                                            read_jsonl, write_json, require)


def validate_record(record, rows, cells):
    require(record.get('status') == 'OK', 'non-successful acquisition needs recovery')
    i, c = record['canonical_index'], record['cell_key']
    require(type(i) is int and 0 <= i < len(rows) and c in cells, 'record outside frozen matrix')
    require(record['identity'] == rows[i]['identity'] and record['cell'] == cells[c]
            and record['seed'] == 20261026+i, 'record identity/recipe/seed differs')
    require(isinstance(record['raw_completion'], str) and isinstance(record['extraction'], dict)
            and isinstance(record['generated_token_ids'], list)
            and record['generated_token_count'] == len(record['generated_token_ids']) <= 8192,
            'raw/token/extraction incomplete')
    require(record.get('target_gold_loaded') is False, 'record outcome barrier differs')
    return i, c


def prior_records(prior_root):
    return [Path(prior_root) / 'runs' / ('worker-%02d' % rank) / 'records.jsonl' for rank in range(16)]


def prepare(inference_dir, prior_root, expected_missing, output, expected_success):
    rows, cells = load_inputs(inference_dir), selected_cells()
    successful = set()
    counters = Counter()
    for path in prior_records(prior_root):
        for record in read_jsonl(path):
            pair = validate_record(record, rows, cells)
            require(pair not in successful, 'duplicate prior successful pair')
            successful.add(pair)
            counters[(record['benchmark'], record['cell_key'])] += 1
    missing = [{'canonical_index': i, 'cell_key': c} for i in range(len(rows)) for c in CELLS
               if (i,c) not in successful]
    declared = json.loads(Path(expected_missing).read_text())
    require(missing == declared and len(successful) == expected_success,
            'recovered source differs from submitted missing-only plan')
    require(len(missing)+len(successful) == 42915, 'frozen population not partitioned')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'missing.json', missing)
    result = {'status': 'RECOVERY_ADMITTED', 'successful': len(successful), 'missing': len(missing),
              'prior_root': str(prior_root), 'disjoint_complete': True, 'target_gold_loaded': False,
              'counts': [{'benchmark':b,'cell_key':c,'recovered':n} for (b,c),n in counters.items()]}
    write_json(output / 'ready.json', result)
    return result


def close(inference_dir, prior_root, current_root):
    rows, cells = load_inputs(inference_dir), selected_cells()
    root = Path(current_root)
    paths = prior_records(prior_root)
    for node in range(2):
        manifest = json.loads((root / 'runs' / ('node-%02d' % node) / 'workers.json').read_text())
        for worker in manifest['workers']:
            paths.append(Path(worker['output_dir']) / 'records.jsonl')
    seen = set()
    for path in paths:
        for record in read_jsonl(path):
            pair = validate_record(record, rows, cells)
            require(pair not in seen, 'cross-attempt successful acquisition duplicated')
            seen.add(pair)
    require(len(seen) == 42915, 'cross-attempt matrix incomplete')
    return merge_and_seal(rows, paths, root / 'sealed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare','close'))
    p.add_argument('--inference-dir',type=Path,required=True)
    p.add_argument('--prior-root',type=Path,required=True)
    p.add_argument('--current-root',type=Path,required=True)
    p.add_argument('--expected-success',type=int)
    args=p.parse_args()
    if args.action=='prepare':
        result=prepare(args.inference_dir,args.prior_root,args.current_root/'missing.json',
                       args.current_root/'recovery',args.expected_success)
    else:
        result=close(args.inference_dir,args.prior_root,args.current_root)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
