#!/usr/bin/env python3
"""GPQA18 independent single-GPU worker; inspect by default."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

from tflt.loopscope.phase13_gpqa_retest import (
    MODEL, REVISION, LEGACY_MODEL_DIR, OSS_REVISION, MAX_LENGTH, EOS_IDS, acquire, assignments, cells,
    load_contract, persist_record, require, write_json)


def verify_snapshot(model_dir, source='exact_snapshot'):
    root = Path(model_dir)
    require(source in ('exact_snapshot', 'existing_phase13_oss'), 'unknown model source')
    if source == 'existing_phase13_oss':
        require(str(root) == LEGACY_MODEL_DIR, 'existing Phase13 OSS model path differs')
        index = json.loads((root / 'model.safetensors.index.json').read_text())
        require(isinstance(index.get('weight_map'), dict) and index['weight_map'],
                'nonempty weight index required')
        files = sorted(set(index['weight_map'].values()) | {
            'config.json', 'generation_config.json', 'model.safetensors.index.json',
            'tokenizer.json', 'tokenizer_config.json'})
        for name in files:
            require((root / name).is_file() and (root / name).stat().st_size > 0,
                    'existing OSS model file missing: ' + name)
        config = json.loads((root / 'config.json').read_text())
        require(config.get('model_type') == 'qwen3' and config.get('num_hidden_layers') == 36
                and config.get('hidden_size') == 2560 and config.get('max_position_embeddings') == MAX_LENGTH
                and config.get('rope_scaling') is None, 'existing OSS architecture differs')
        for name in ('generation_config.json', 'tokenizer.json', 'tokenizer_config.json'):
            require(isinstance(json.loads((root / name).read_text()), dict),
                    'invalid model/tokenizer metadata: ' + name)
        # File presence/config consistency cannot establish a Hugging Face weight revision.
        return dict(model=MODEL, revision=OSS_REVISION, tokenizer_revision=OSS_REVISION,
                    model_dir=str(root), model_source=source,
                    acquisition_method='existing_phase13_oss_read_only',
                    revision_verified=False, required_files_present=True, files=files)
    provenance = json.loads((root / 'provenance.json').read_text())
    require(provenance['model'] == MODEL and provenance['revision'] == REVISION
            and provenance['tokenizer_revision'] == REVISION
            and provenance['acquisition_method'] == 'huggingface_snapshot_download'
            and provenance['source_url'] == f'https://huggingface.co/{MODEL}/tree/{REVISION}'
            and provenance['complete'] is True, 'exact snapshot acquisition receipt required')
    index = json.loads((root / 'model.safetensors.index.json').read_text())
    files = sorted(set(index['weight_map'].values()) | {
        'config.json', 'generation_config.json', 'model.safetensors.index.json',
        'tokenizer.json', 'tokenizer_config.json'})
    require(set(files) <= set(provenance['files']), 'receipt lacks required snapshot files')
    for name in files:
        require((root / name).is_file() and (root / name).stat().st_size > 0,
                'snapshot file missing: ' + name)
        require((root / name).stat().st_size == provenance['sizes'][name],
                'mounted file size differs from acquisition receipt: ' + name)
    return provenance


def load_runtime(model_dir, profile, source='exact_snapshot'):
    provenance = verify_snapshot(model_dir, source)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    expected = {'cu121': ('2.3.1+cu121', '12.1'), 'cu128': ('2.10.0+cu128', '12.8')}
    require(profile in expected, 'unknown runtime profile')
    require((torch.__version__, torch.version.cuda) == expected[profile], 'runtime profile mismatch')
    require(importlib.metadata.version('transformers') == '4.51.3', 'transformers version differs')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and 'A100' in torch.cuda.get_device_name(0).upper(), 'one A100 visible per worker required')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
        torch_dtype=torch.bfloat16).to('cuda').eval()
    require(model.dtype == torch.bfloat16 and model.config.model_type == 'qwen3'
            and model.config.num_hidden_layers == 36 and model.config.hidden_size == 2560
            and model.config.max_position_embeddings == MAX_LENGTH
            and model.config.rope_scaling is None, 'frozen model architecture/dtype differs')
    require(model.generation_config.eos_token_id == EOS_IDS
            and tokenizer.pad_token_id == 151643, 'native EOS/pad differs')
    torch.set_grad_enabled(False)
    env = dict(model=MODEL, model_revision=provenance['revision'],
        tokenizer_revision=provenance['tokenizer_revision'], model_source=source,
        model_dir=str(model_dir), provenance=provenance, runtime_profile=profile,
        python=sys.version, executable=sys.executable, platform=platform.platform(),
        torch=torch.__version__, torch_file=torch.__file__, transformers=importlib.metadata.version('transformers'),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0), total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        attention_implementation=model.config._attn_implementation,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
        dtype=str(model.dtype), target_gold_loaded=False)
    return torch, model, tokenizer, env


def run(args):
    manifest = load_contract(args.manifest, args.prompt_template)
    require(args.model_source == manifest.get('model_source', 'exact_snapshot'),
            'worker model source differs from manifest')
    # JSONL uses LF records; str.splitlines also splits valid U+2028 inside JSON strings.
    with args.inputs.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    pairs = json.loads(args.pairs.read_text()) if args.pairs else None
    work = assignments(rows, manifest, args.wave, args.world_size, args.rank, pairs)
    if not args.execute:
        print(json.dumps(dict(status='INSPECT_ONLY', assigned=len(work), wave=args.wave)))
        return
    require(args.mode == 'preflight' or args.max_new_tokens == 8192, 'formal budget must be 8192')
    from phase12_worker import LayerCalls, interrupt_on_termination
    start = time.monotonic()
    completed = 0
    worker_dir = args.output_dir / 'attempts' / args.attempt_id / 'workers' / str(args.rank)
    worker_dir.mkdir(parents=True, exist_ok=False)
    with interrupt_on_termination():
        try:
            torch, model, tokenizer, env = load_runtime(args.model_dir, args.runtime_profile, args.model_source)
            env.update(packing=args.packing, worker_id=args.rank,
                       cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), source_commit=args.source_commit)
            write_json(worker_dir / 'environment.json', env)
            group_cells = cells(manifest)
            for group in sorted({g for _, g in work}):
                write_json(args.output_dir / 'groups' / group / 'attempts' / args.attempt_id /
                           'workers' / str(args.rank) / 'runtime.json', env)
            for row, group in work:
                require(tokenizer.encode(row['prompt'], add_special_tokens=False) == row['input_ids'],
                        'worker tokenizer differs from prepared input')
                # Same seed for every group/question; greedy execution, no option reshuffle.
                torch.manual_seed(manifest['model_seed'])
                torch.cuda.manual_seed_all(manifest['model_seed'])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                began = time.monotonic()
                result = acquire(torch, model, tokenizer, row, group_cells[group], LayerCalls, args.max_new_tokens)
                torch.cuda.synchronize()
                record = dict(schema='loopscope.gpqa18.raw.v1', status='OK', group_id=group,
                    identity=row['identity'], source_index=row['source_index'],
                    config=group_cells[group], user_message=row['user_message'], prompt=row['prompt'],
                    input_token_ids=row['input_ids'], choices=row['choices'], choice_labels=row['choice_labels'],
                    displayed_choice_indices=row['displayed_choice_indices'], model_seed=manifest['model_seed'],
                    elapsed_seconds=time.monotonic()-began,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    target_gold_loaded=False, mode=args.mode, **result)
                persist_record(args.output_dir, args.attempt_id, args.rank, record)
                completed += 1
                print(json.dumps(dict(event='record_closed', group_id=group,
                                      source_index=row['source_index'], completed=completed)), flush=True)
            write_json(worker_dir / 'complete.json', dict(completed=completed, assigned=len(work),
                elapsed_seconds=time.monotonic()-start, target_gold_loaded=False))
        except BaseException as exc:
            write_json(worker_dir / 'failure.json', dict(completed=completed,
                exception=type(exc).__name__, reason=str(exc), oom='out of memory' in str(exc).lower()))
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'prompt-template', 'inputs', 'model-dir', 'output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--pairs', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--wave', type=int, choices=(1, 2), required=True)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--packing', type=int, default=1)
    p.add_argument('--attempt-id', required=True)
    p.add_argument('--runtime-profile', choices=('cu121', 'cu128'), required=True)
    p.add_argument('--model-source', choices=('exact_snapshot', 'existing_phase13_oss'), default='exact_snapshot')
    p.add_argument('--source-commit', required=True)
    p.add_argument('--mode', choices=('preflight', 'formal'), default='formal')
    p.add_argument('--max-new-tokens', type=int, default=8192)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
