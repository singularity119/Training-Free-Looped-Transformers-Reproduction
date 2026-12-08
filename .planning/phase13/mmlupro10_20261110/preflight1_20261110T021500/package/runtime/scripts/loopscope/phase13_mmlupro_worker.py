#!/usr/bin/env python3
"""Gate I MMLU-Pro worker: independent batch-one inference, no gold or scoring."""
import argparse
import json
import os
from pathlib import Path
import time

from tflt.loopscope.phase13_gpqa_retest import (
    GROUPS, acquire, assignments, cells, persist_record, require, write_json)
from phase13_gpqa_retest_worker import load_runtime


def load_inputs(args):
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    actual = [(g['group_id'], g['k'], g['policy'],
               g.get('strength', g.get('lambda0', g.get('gamma'))), g['wave'])
              for g in manifest['groups']]
    require(actual == list(GROUPS), '18-group membership/order/recipe differs')
    require(args.model_source == manifest['model_source'], 'model source differs')
    # Iterate physical LF records: splitlines also splits U+2028 inside JSON strings.
    with args.inputs.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    require(len({r['identity'] for r in rows}) == len(rows)
            and len({r['source_index'] for r in rows}) == len(rows), 'duplicate panel identity')
    for row in rows:
        require(not ({'answer', 'answer_index', 'gold', 'target'} & row.keys()), 'gold field in panel')
        require(2 <= len(row['choices']) <= 26
                and row['choice_labels'] == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(row['choices'])])
                and row['displayed_choice_indices'] == list(range(len(row['choices']))),
                'invalid original-order choices')
        require(all(key in row for key in ('question_id', 'category', 'user_message', 'prompt', 'input_ids')),
                'incomplete prepared row')
    pairs = json.loads(args.pairs.read_text()) if args.pairs else None
    return manifest, assignments(rows, manifest, args.wave, args.world_size, args.rank, pairs)


def run(args):
    manifest, work = load_inputs(args)
    if not args.execute:
        print(json.dumps(dict(status='INSPECT_ONLY', assigned=len(work), wave=args.wave,
                              global_worker_rank=args.rank, global_worker_world=args.world_size)))
        return
    require(args.mode == 'preflight' or args.max_new_tokens == 8192, 'formal budget must be 8192')
    from phase12_worker import LayerCalls, interrupt_on_termination
    started = time.monotonic()
    completed = 0
    worker_dir = args.output_dir / 'attempts' / args.attempt_id / 'workers' / str(args.rank)
    worker_dir.mkdir(parents=True, exist_ok=False)
    with interrupt_on_termination():
        try:
            torch, model, tokenizer, env = load_runtime(args.model_dir, args.runtime_profile, args.model_source)
            env.update(packing=args.packing, worker_id=args.rank,
                       global_worker_world=args.world_size,
                       node_index=os.environ.get('MMLUPRO_NODE_INDEX'),
                       hostname=os.uname().nodename,
                       cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       source_commit=args.source_commit)
            write_json(worker_dir / 'environment.json', env)
            group_cells = cells(manifest)
            for group in sorted({g for _, g in work}):
                write_json(args.output_dir / 'groups' / group / 'attempts' / args.attempt_id /
                           'workers' / str(args.rank) / 'runtime.json', env)
            for row, group in work:
                require(tokenizer.encode(row['prompt'], add_special_tokens=False) == row['input_ids'],
                        'worker tokenizer differs from prepared input')
                torch.manual_seed(manifest['model_seed'])
                torch.cuda.manual_seed_all(manifest['model_seed'])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                began = time.monotonic()
                result = acquire(torch, model, tokenizer, row, group_cells[group], LayerCalls, args.max_new_tokens)
                torch.cuda.synchronize()
                record = dict(schema='loopscope.mmlupro18.raw.v1', status='OK', group_id=group,
                    identity=row['identity'], source_index=row['source_index'],
                    question_id=row['question_id'], category=row['category'],
                    config=group_cells[group], user_message=row['user_message'], prompt=row['prompt'],
                    input_token_ids=row['input_ids'], choices=row['choices'], choice_labels=row['choice_labels'],
                    displayed_choice_indices=row['displayed_choice_indices'], model_seed=manifest['model_seed'],
                    global_worker_rank=args.rank, global_worker_world=args.world_size,
                    elapsed_seconds=time.monotonic()-began,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    target_gold_loaded=False, mode=args.mode, **result)
                persist_record(args.output_dir, args.attempt_id, args.rank, record)
                completed += 1
                print(json.dumps(dict(event='record_closed', group_id=group,
                                      source_index=row['source_index'], completed=completed)), flush=True)
            write_json(worker_dir / 'complete.json', dict(completed=completed, assigned=len(work),
                global_worker_rank=args.rank, global_worker_world=args.world_size,
                elapsed_seconds=time.monotonic()-started, target_gold_loaded=False))
        except BaseException as exc:
            write_json(worker_dir / 'failure.json', dict(completed=completed,
                exception=type(exc).__name__, reason=str(exc), oom='out of memory' in str(exc).lower()))
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'inputs', 'model-dir', 'output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--pairs', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--wave', type=int, choices=(1, 2), required=True)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--packing', type=int, default=1)
    p.add_argument('--attempt-id', required=True)
    p.add_argument('--runtime-profile', choices=('cu121',), required=True)
    p.add_argument('--model-source', choices=('existing_phase13_oss',), default='existing_phase13_oss')
    p.add_argument('--source-commit', required=True)
    p.add_argument('--mode', choices=('preflight', 'formal'), default='formal')
    p.add_argument('--max-new-tokens', type=int, default=8192)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
