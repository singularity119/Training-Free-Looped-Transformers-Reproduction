#!/usr/bin/env python3
"""Phase14 final-checkpoint GPQA worker; only aggregate metadata reaches stdout."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

from tflt.loopscope.phase14_gpqa import (EOS_IDS, GROUPS, MAX_LENGTH, MAX_NEW_TOKENS,
    persist_record, require, termination, write_json)


def load_runtime(model_dir, checkpoint_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tflt.loopscope.phase14_model import Phase14LoopModel
    require(importlib.metadata.version('transformers') == '4.57.1', 'requires transformers 4.57.1')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one visible GPU required')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    require(base.config.model_type == 'qwen3' and base.config.num_hidden_layers == 36
        and base.config.hidden_size == 2560 and base.config.max_position_embeddings == MAX_LENGTH
        and base.config.rope_scaling is None, 'base architecture differs')
    require(base.generation_config.eos_token_id == EOS_IDS and tokenizer.pad_token_id == 151643,
        'EOS/pad differs')
    model = Phase14LoopModel(base, scope='FULL', checkpoint_layers=False,
                             window=(15, 18), iterations=2)
    config = model.load_checkpoint(checkpoint_dir)
    model.to('cuda').eval()
    torch.set_grad_enabled(False)
    env = {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'transformers': importlib.metadata.version('transformers'), 'dtype': str(base.dtype),
        'attention_implementation': base.config._attn_implementation,
        'gpu': torch.cuda.get_device_name(0),
        'total_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
        'checkpoint_dir': str(checkpoint_dir), 'checkpoint_config': config,
        'model_dir': str(model_dir), 'model_revision': 'UNVERIFIED_OSS_COPY',
        'runtime_class': 'Phase14LoopModel', 'window': [15, 18], 'iterations': 2,
        'euler_step': 0.5, 'training_regularization_applied': False,
        'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
        'tf32_cudnn': torch.backends.cudnn.allow_tf32, 'target_gold_loaded': False}
    return torch, model, tokenizer, env


def generate(torch, model, ids, limit=MAX_NEW_TOKENS):
    require(ids and len(ids)+limit <= MAX_LENGTH, 'context overflow')
    output, cache = [], None
    current = torch.tensor([ids], dtype=torch.long, device='cuda')
    with torch.inference_mode():
        for _ in range(limit):
            result = model(current, use_cache=True, past_key_values=cache, return_logits=False)
            logits = model.base.lm_head(result['hidden_states'][:, -1:, :])[:, -1, :]
            require(bool(torch.isfinite(logits).all()), 'nonfinite generation logits')
            token = int(logits.argmax(-1).item())
            output.append(token)
            cache = result['past_key_values']
            del result, logits
            if token in EOS_IDS:
                break
            current = torch.tensor([[token]], dtype=torch.long, device='cuda')
    return output


def close_cache_diagnostic(path, steps):
    report = {'status': 'OK' if all(step['allclose'] and step['argmax_equal']
                  and step['topology_valid'] and step['finite'] for step in steps) else 'FAILED',
        'synthetic': True, 'steps': steps, 'atol': 0.125, 'rtol': 0.02,
        'compared_steps': len(steps), 'target_gold_loaded': False}
    write_json(path, report)
    require(report['status'] == 'OK', 'cache diagnostic failed; see cache_diagnostic.json')
    return report


def cache_diagnostic(torch, model, tokenizer, path):
    ids = tokenizer.encode('Synthetic cache engineering check: one two three four.', add_special_tokens=False)
    require(len(ids) > 4, 'synthetic prefix too short')
    prefix, suffix = ids[:-3], ids[-3:]
    steps = []
    with torch.inference_mode():
        cached = model(torch.tensor([prefix], device='cuda'), use_cache=True, return_logits=False)
        cache = cached['past_key_values']
        del cached
        for step, token in enumerate(suffix):
            prefix.append(token)
            cached = model(torch.tensor([[token]], device='cuda'), use_cache=True,
                           past_key_values=cache, return_logits=False)
            full = model(torch.tensor([prefix], device='cuda'), use_cache=False, return_logits=False)
            a = model.base.lm_head(cached['hidden_states'][:, -1:, :]).float()
            b = model.base.lm_head(full['hidden_states'][:, -1:, :]).float()
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            difference = (a-b).abs()
            violations = ~(difference <= (0.125 + 0.02*b.abs()))
            cache = cached['past_key_values']
            steps.append({'step': step, 'finite': finite,
                'max_absolute_error': float(difference.max()) if finite else None,
                'mean_absolute_error': float(difference.mean()) if finite else None,
                'violating_count': int(violations.sum()),
                'violating_fraction': float(violations.float().mean()),
                'compared_elements': a.numel(),
                'argmax_equal': bool(torch.equal(a.argmax(-1), b.argmax(-1))) if finite else False,
                'allclose': bool(torch.allclose(a, b, atol=0.125, rtol=0.02)),
                'topology_valid': len(cache.slots) == 40 and cache.seen_tokens == len(prefix)
                    and all(v[0].shape[-2] == len(prefix) and v[1].shape[-2] == len(prefix)
                            for v in cache.slots.values()),
                'cache_slots': len(cache.slots)})
            del cached, full, a, b, difference, violations
    del cache
    report = close_cache_diagnostic(path, steps)
    return ids, report


def preflight(torch, model, tokenizer, rows, diagnostic_path):
    ids, diagnostic = cache_diagnostic(torch, model, tokenizer, diagnostic_path)
    worst = max(step['max_absolute_error'] for step in diagnostic['steps'])
    matches = [step['argmax_equal'] for step in diagnostic['steps']]
    tokens = generate(torch, model, ids, 8)
    # Materialize the full request KV shape with synthetic values. This checks
    # allocation and a final decode step without generating additional GPQA text.
    longest = max(rows, key=lambda row: len(row['input_ids']))
    synthetic_ids = (ids * ((len(longest['input_ids']) + len(ids)-1)//len(ids)))[:len(longest['input_ids'])]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        actual = model(torch.tensor([synthetic_ids], device='cuda'),
                       use_cache=True, return_logits=False)
        logits = model.base.lm_head(actual['hidden_states'][:, -1:, :])
        require(bool(torch.isfinite(logits).all()), 'nonfinite longest-prefix logits')
        cache = actual['past_key_values']
        del actual, logits
        target = len(longest['input_ids']) + MAX_NEW_TOKENS - 1
        for key in list(cache.slots):
            old_k, old_v = cache.slots.pop(key)
            shape = list(old_k.shape)
            shape[-2] = target
            new_k = old_k.new_zeros(shape)
            new_v = old_v.new_zeros(shape)
            new_k[..., :old_k.shape[-2], :] = old_k
            new_v[..., :old_v.shape[-2], :] = old_v
            cache.slots[key] = (new_k, new_v)
            del old_k, old_v, new_k, new_v
        cache.seen_tokens = target
        final = model(torch.tensor([[ids[-1]]], device='cuda'), use_cache=True,
                      past_key_values=cache, return_logits=False)
        logits = model.base.lm_head(final['hidden_states'][:, -1:, :])
        require(bool(torch.isfinite(logits).all()), 'nonfinite full-KV synthetic logits')
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        context = max(0, total-free-torch.cuda.memory_reserved())
        peak_reserved = torch.cuda.max_memory_reserved()
        peak_allocated = torch.cuda.max_memory_allocated()
        del final, logits, cache
    return {'status': 'OK', 'synthetic': True, 'cache_max_absolute_error': worst,
        'cache_allclose_atol': 0.125, 'cache_allclose_rtol': 0.02,
        'greedy_argmax_matches': matches, 'generated_tokens': len(tokens),
        'cache_slots': 40, 'target_gold_loaded': False,
        'memory_probe': 'synthetic_max_input_prefill_then_full_KV_final_decode',
        'max_input_tokens': len(longest['input_ids']), 'full_kv_tokens': target+1,
        'total_memory_bytes': total, 'cuda_context_bytes': context,
        'peak_reserved_bytes': peak_reserved, 'peak_allocated_bytes': peak_allocated,
        'oom_count': 0}


def run(args):
    require(args.group in GROUPS and 0 <= args.rank < args.world_size, 'invalid group/shard')
    with args.inputs.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == 448 and len({r['identity'] for r in rows}) == 448, 'Main448 required')
    work = rows[args.rank::args.world_size]
    if args.indices:
        selected = json.loads(args.indices.read_text())
        require(len(selected) == len(set(selected)) and set(selected) <= set(range(448)), 'invalid retry indices')
        work = [r for r in work if r['source_index'] in selected]
    if not args.execute:
        print(json.dumps({'status': 'INSPECT_ONLY', 'assigned': len(work), 'mode': args.mode}))
        return
    root = args.output_dir/'groups'/args.group/'attempts'/args.attempt_id/'workers'/str(args.rank)
    root.mkdir(parents=True, exist_ok=False)
    start, completed = time.monotonic(), 0
    try:
        torch, model, tokenizer, env = load_runtime(args.model_dir, args.checkpoint_dir)
        env.update(worker_id=args.rank, world_size=args.world_size,
                   cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        write_json(root/'environment.json', env)
        if args.mode == 'cache-diagnostic':
            cache_diagnostic(torch, model, tokenizer, root/'cache_diagnostic.json')
        elif args.mode == 'preflight':
            torch.cuda.reset_peak_memory_stats()
            report = preflight(torch, model, tokenizer, rows, root/'cache_diagnostic.json')
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(root/'preflight.json', report)
        else:
            for row in work:
                require(tokenizer.encode(row['prompt'], add_special_tokens=False) == row['input_ids'],
                        'worker tokenizer mismatch')
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                began = time.monotonic()
                tokens = generate(torch, model, row['input_ids'])
                torch.cuda.synchronize()
                record = {'schema': 'loopscope.phase14.gpqa.raw.v1', 'status': 'OK',
                    'group_id': args.group, 'identity': row['identity'],
                    'source_index': row['source_index'], 'input_token_ids': row['input_ids'],
                    'generated_token_ids': tokens,
                    'generated_text': tokenizer.decode(tokens, skip_special_tokens=True),
                    'elapsed_seconds': time.monotonic()-began,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'target_gold_loaded': False, 'extraction_status': 'DEFERRED_TO_SEAL',
                    'mode': 'formal', **termination(tokens)}
                persist_record(args.output_dir, args.attempt_id, args.rank, record)
                completed += 1
                print(json.dumps({'event': 'record_closed', 'group': args.group,
                                  'completed': completed, 'assigned': len(work)}), flush=True)
        write_json(root/'complete.json', {'completed': completed, 'assigned': len(work),
            'mode': args.mode, 'elapsed_seconds': time.monotonic()-start, 'target_gold_loaded': False})
    except BaseException as exc:
        write_json(root/'failure.json', {'completed': completed, 'exception': type(exc).__name__,
            'oom': 'out of memory' in str(exc).lower()})
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model-dir', 'checkpoint-dir', 'inputs', 'output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--group', choices=GROUPS, required=True)
    p.add_argument('--attempt-id', required=True)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--mode', choices=('preflight', 'formal', 'cache-diagnostic'), default='formal')
    p.add_argument('--indices', type=Path)
    p.add_argument('--execute', action='store_true')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
