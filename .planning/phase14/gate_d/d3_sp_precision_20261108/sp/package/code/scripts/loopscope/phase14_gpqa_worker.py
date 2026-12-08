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


def close_cache_diagnostic(path, steps, enforce=True):
    report = {'status': 'OK' if all(step['allclose'] and step['argmax_equal']
                  and step['topology_valid'] and step['finite'] for step in steps) else 'FAILED',
        'synthetic': True, 'steps': steps, 'atol': 0.125, 'rtol': 0.02,
        'compared_steps': len(steps), 'target_gold_loaded': False}
    write_json(path, report)
    if enforce:
        require(report['status'] == 'OK', 'cache diagnostic failed; see cache_diagnostic.json')
    return report


def compare_cache_path(torch, model, ids, atol, rtol):
    prefix, suffix = ids[:-3], ids[-3:]
    steps, values = [], []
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
            violations = ~(difference <= (atol + rtol*b.abs()))
            cache = cached['past_key_values']
            steps.append({'step': step, 'finite': finite,
                'max_absolute_error': float(difference.max()) if finite else None,
                'mean_absolute_error': float(difference.mean()) if finite else None,
                'violating_count': int(violations.sum()),
                'violating_fraction': float(violations.float().mean()),
                'compared_elements': a.numel(),
                'argmax_equal': bool(torch.equal(a.argmax(-1), b.argmax(-1))) if finite else False,
                'allclose': bool(torch.allclose(a, b, atol=atol, rtol=rtol)),
                'topology_valid': len(cache.slots) == 40 and cache.seen_tokens == len(prefix)
                    and all(v[0].shape[-2] == len(prefix) and v[1].shape[-2] == len(prefix)
                            for v in cache.slots.values()),
                'cache_slots': len(cache.slots)})
            values.append((a.detach().cpu(), b.detach().cpu()))
            del cached, full, a, b, difference, violations
    del cache
    return steps, values


def precision_reference(torch, model, ids, bf16_values, path):
    """Same BF16-representable weights, promoted only for synthetic diagnosis."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    before_dtype = next(model.parameters()).dtype
    before_tf32 = torch.backends.cuda.matmul.allow_tf32
    before_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    before_matmul_precision = torch.get_float32_matmul_precision()
    before_sdpa = {name: getattr(torch.backends.cuda, name+'_sdp_enabled')()
                   for name in ('flash', 'math', 'mem_efficient', 'cudnn')}
    before_attention = model.base.config._attn_implementation
    # Rotary buffers can remain FP32 even when parameters are BF16. Preserve
    # their values/dtypes instead of silently downcasting them on restoration.
    buffers = [(module, name, value.detach().clone()) for module in model.modules()
               for name, value in module._buffers.items() if value is not None]
    require(before_dtype == torch.bfloat16 and before_attention == 'sdpa',
            'unexpected formal precision before reference')
    reference_steps, comparisons = [], []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.float()
        with sdpa_kernel(SDPBackend.MATH):
            reference_steps, reference_values = compare_cache_path(torch, model, ids, 1e-4, 1e-4)
        for step, (bf16_pair, fp32_pair) in enumerate(zip(bf16_values, reference_values)):
            item = {'step': step}
            for name, approximate, reference in zip(('cached', 'full'), bf16_pair, fp32_pair):
                delta = (approximate-reference).abs()
                item[name] = {'max_absolute_error': float(delta.max()),
                    'mean_absolute_error': float(delta.mean()),
                    'argmax_equal': bool(torch.equal(approximate.argmax(-1), reference.argmax(-1)))}
            comparisons.append(item)
        del reference_values
    finally:
        model.to(dtype=before_dtype)
        for module, name, original in buffers:
            module._buffers[name] = original
        torch.set_float32_matmul_precision(before_matmul_precision)
        torch.backends.cuda.matmul.allow_tf32 = before_tf32
        torch.backends.cudnn.allow_tf32 = before_cudnn_tf32
        torch.cuda.empty_cache()
    restored = (all(p.dtype == before_dtype for p in model.parameters())
        and model.base.config._attn_implementation == before_attention
        and torch.backends.cuda.matmul.allow_tf32 == before_tf32
        and torch.backends.cudnn.allow_tf32 == before_cudnn_tf32
        and torch.get_float32_matmul_precision() == before_matmul_precision
        and all(getattr(torch.backends.cuda, name+'_sdp_enabled')() == enabled
                for name, enabled in before_sdpa.items())
        and all(module._buffers[name].dtype == original.dtype
                and torch.equal(module._buffers[name], original) for module, name, original in buffers))
    strict = len(reference_steps) == 3 and all(s['finite'] and s['topology_valid']
        and s['argmax_equal'] and s['allclose'] for s in reference_steps)
    cross_argmax = len(comparisons) == 3 and all(
        s[path_name]['argmax_equal'] for s in comparisons for path_name in ('cached', 'full'))
    report = {'status': 'NUMERICAL_PRECISION_DIAGNOSED' if strict and cross_argmax and restored else 'FAILED',
        'synthetic': True, 'reference_dtype': 'float32', 'reference_attention_backend': 'MATH',
        'reference_tf32': False, 'atol': 1e-4, 'rtol': 1e-4,
        'same_weights_promoted_from_bfloat16': True, 'steps': reference_steps,
        'bf16_vs_fp32': comparisons, 'strict_reference_passed': strict,
        'cross_precision_argmax_equal': cross_argmax, 'formal_runtime_restored': restored,
        'restored_buffers': len(buffers), 'restored_matmul_precision': before_matmul_precision,
        'restored_tf32_matmul': before_tf32, 'restored_tf32_cudnn': before_cudnn_tf32,
        'restored_sdpa_backends': before_sdpa,
        'bf16_allclose_failed': True, 'bf16_tolerance_unchanged': True,
        'interpretation': 'synthetic_cached_full_difference_disappears_in_FP32_math',
        'target_gold_loaded': False}
    write_json(path, report)
    require(report['status'] == 'NUMERICAL_PRECISION_DIAGNOSED',
            'precision reference did not close; see precision_reference.json')
    return report


def cache_diagnostic(torch, model, tokenizer, path):
    ids = tokenizer.encode('Synthetic cache engineering check: one two three four.', add_special_tokens=False)
    require(len(ids) > 4, 'synthetic prefix too short')
    steps, values = compare_cache_path(torch, model, ids, .125, .02)
    report = close_cache_diagnostic(path, steps, enforce=False)
    if report['status'] != 'OK':
        require(all(s['finite'] and s['topology_valid'] and s['argmax_equal'] for s in steps),
                'non-numerical cache failure; reference cannot authorize formal')
        reference = precision_reference(torch, model, ids, values,
                                        Path(path).with_name('precision_reference.json'))
        report = {**report, 'acceptance': reference['status']}
    else:
        report = {**report, 'acceptance': 'BF16_ALLCLOSE_PASSED'}
    del values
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
        'cache_bf16_status': diagnostic['status'], 'cache_acceptance': diagnostic['acceptance'],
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
