"""Read-only full acquisition audit. No answer extraction, gold, or scoring."""
import collections
import csv
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'package/runtime/src'))
from tflt.loopscope.phase13_gpqa_retest import load_contract, load_rows, cells, PROMPT

OUT = ROOT / 'terminal_readback/output'
CLOUD = '/jindofs_temp/users/557030/tflt/phase13/gpqa_retest/' + ROOT.name + '/output/'


def read(path):
    return json.loads(Path(path).read_text())


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    check((ROOT / 'download_complete.json').exists(), 'full download not closed')
    manifest = load_contract(ROOT / 'package/plan_manifest.json', ROOT / 'package/prompt_v1.txt')
    expected_cells = cells(manifest)
    source = load_rows(ROOT / 'package/inputs/instruct-pool.json')
    with (OUT / 'inputs/panel.jsonl').open() as stream:
        panel = [json.loads(line) for line in stream]
    check(len(panel) == 448 and [r['source_index'] for r in panel] == list(range(448)), 'panel coverage')
    for row, original in zip(panel, source):
        check(all(row[k] == v for k, v in original.items()), 'input changed')
        message = PROMPT.format(question=original['question'], **dict(zip(
            ('option_A', 'option_B', 'option_C', 'option_D'), original['choices'])))
        check(row['user_message'] == message and message in row['prompt'], 'prompt text changed')
        check(row['displayed_choice_indices'] == list(range(4)), 'displayed options changed')
    check((OUT / 'inputs/prompt_template.txt').read_bytes() == (ROOT / 'package/prompt_v1.txt').read_bytes(), 'prompt template changed')
    launch = read(OUT / 'run_manifest.json')
    check(launch['contract'] == manifest, 'run contract mismatch')
    check(launch['launch'] == read(ROOT / 'runtime_config.json'), 'launch config mismatch')
    files = read(ROOT / 'terminal_objects.json')
    remote = {r['key']: r for r in files}
    check(not [r for r in files if r['key'].endswith('/failure.json')], 'failure receipt exists')
    environments = list((OUT / 'attempts').glob('*/workers/*/environment.json'))
    completions = list((OUT / 'attempts').glob('*/workers/*/complete.json'))
    check(len(environments) == len(completions) == 96, 'two waves of 48 workers required')
    envs = {}
    signatures = set()
    fields = ['model', 'model_revision', 'tokenizer_revision', 'model_source', 'model_dir',
        'runtime_profile', 'python', 'torch', 'transformers', 'cuda', 'cudnn', 'gpu',
        'total_memory_bytes', 'attention_implementation', 'tf32_matmul', 'tf32_cudnn', 'dtype', 'packing']
    for path in environments:
        env = read(path)
        wave = path.relative_to(OUT / 'attempts').parts[0]
        rank = int(path.parent.name)
        check(env['worker_id'] == rank and env['cuda_visible_devices'] == str(rank // 6), 'GPU worker assignment')
        check(env['torch'] == '2.3.1+cu121' and env['transformers'] == '4.51.3'
            and env['cuda'] == '12.1' and env['packing'] == 6
            and env['dtype'] == 'torch.bfloat16' and 'A100' in env['gpu']
            and env['target_gold_loaded'] is False
            and env['model_revision'] == env['tokenizer_revision'] == 'UNVERIFIED_OSS_COPY', 'environment contract')
        signatures.add(json.dumps({k: env[k] for k in fields}, sort_keys=True))
        envs[(wave, rank)] = env
        done = read(path.parent / 'complete.json')
        expected = 56 if wave == 'formal4-wave1' else 112
        check(done['completed'] == done['assigned'] == expected and done['target_gold_loaded'] is False, 'worker completion')
    check(len(signatures) == 1, 'environment differs across workers/waves')
    results = []
    canonical = []
    for spec in manifest['groups']:
        group = spec['group_id']
        wave = 'formal4-wave' + str(spec['wave'])
        base = OUT / 'groups' / group
        check(read(base / 'config.json') == expected_cells[group], 'group config')
        paths = sorted(base.glob('attempts/*/workers/*/records/*.jsonl'))
        check(len(paths) == 448, group + ' raw count')
        seen = set()
        truncations = tokens = 0
        peak_allocated = peak_reserved = 0
        total_elapsed = 0.0
        for path in paths:
            r = read(path)
            i = r['source_index']
            check(i in range(448) and i not in seen, group + ' duplicate/foreign identity')
            seen.add(i)
            expected = panel[i]
            rank = int(path.parents[1].name)
            check(wave in path.parts, 'wrong wave')
            check(r['group_id'] == group and r['identity'] == expected['identity']
                and r['status'] == 'OK' and r['mode'] == 'formal'
                and r['target_gold_loaded'] is False, 'record identity/status')
            check(r['config'] == expected_cells[group] and r['model_seed'] == 20261104, 'record recipe')
            for key in ['user_message', 'prompt', 'choices', 'choice_labels', 'displayed_choice_indices']:
                check(r[key] == expected[key], 'record input ' + key)
            check(r['input_token_ids'] == expected['input_ids'], 'input token projection')
            ids = r['generated_token_ids']
            n = len(ids)
            check(0 < n <= 8192 and all(type(t) is int and t >= 0 for t in ids), 'generated token IDs')
            eos = ids[-1] in (151645, 151643)
            check(eos or n == 8192, 'premature termination')
            check(r['generated_token_count'] == n and r['end_reason'] == ('eos' if eos else 'length_limit')
                and r['truncated'] == (not eos) and r['max_new_tokens'] == 8192, 'termination metadata')
            check(isinstance(r['raw_completion'], str) and isinstance(r['generated_text_with_special_tokens'], str), 'raw missing')
            check(r['extraction_status'] == 'DEFERRED_TO_SCORING_GATE', 'extraction scope')
            gen = r['effective_generation_config']
            check(all(gen[k] == v for k, v in dict(max_new_tokens=8192, do_sample=False,
                num_beams=1, repetition_penalty=1.0, use_cache=True, eos_token_id=[151645,151643],
                pad_token_id=151643).items()), 'generation settings')
            proof = r['runtime_evidence']
            multiplier = 1 if group == 'Native' else spec['k'] + 1
            runtime = None if spec['policy'] in ('native', 'loop') else ('Phase13Runtime' if group in ('A','B','B-MN') else 'Phase11Runtime')
            check(proof['residual_transform'] == runtime and proof['spectral_runtime_created'] == (runtime is not None)
                and proof['direction_fitting_enabled'] == (runtime is not None), 'runtime route')
            check(proof['prefill_count'] == 1 and proof['decode_count'] == n-1
                and proof['cache_growth_closed'] is True
                and proof['last_cache_length'] == len(expected['input_ids']) + n-1, 'cache lifecycle')
            check(proof['calls_per_forward_per_layer'] == multiplier
                and set(proof['original_layer_calls']) == {'15','16','17','18'}, 'layer calls')
            check(all(v == dict(prefill=multiplier, decode=(n-1)*multiplier)
                for v in proof['original_layer_calls'].values()), 'layer call counts')
            diag = r['diagnostics']
            if runtime:
                check(diag['bank_released'] is True and diag['decode_refits'] == 0, 'spectral cleanup/refit')
            else:
                check(diag['status'] == 'NO_RESIDUAL_CALLBACK', 'unexpected callback')
            progress = read(path.parent.parent / 'progress' / (path.stem + '.json'))
            check(progress['status'] == 'RECORD_CLOSED_AND_READ_BACK'
                and progress['identity'] == r['identity'] and progress['source_index'] == i, 'readback closure')
            check(read(path.parent.parent / 'runtime.json') == envs[(wave, rank)], 'group environment')
            truncations += not eos
            tokens += n
            total_elapsed += r['elapsed_seconds']
            peak_allocated = max(peak_allocated, r['peak_allocated_bytes'])
            peak_reserved = max(peak_reserved, r['peak_reserved_bytes'])
            canonical.append(dict(group_id=group, source_index=i, identity=r['identity'], local_path=str(path),
                cloud_path=CLOUD+str(path.relative_to(OUT)), truncated=not eos))
        with (base / 'index.jsonl').open() as stream:
            index = [json.loads(line) for line in stream]
        check(len(index) == 448 and {v['source_index'] for v in index} == set(range(448)), 'canonical index')
        actual = {x['source_index']: x for x in canonical if x['group_id'] == group}
        check(all(v['path'] == actual[v['source_index']]['cloud_path']
            and v['identity'] == actual[v['source_index']]['identity']
            and v['truncated'] == actual[v['source_index']]['truncated'] for v in index), 'canonical index content')
        coverage = read(base / 'coverage.json')
        check(coverage['valid'] == 448 and coverage['truncated'] == truncations
            and not coverage['missing'] and not coverage['invalid'] and not coverage['ignored_duplicate_paths'], 'coverage mismatch')
        check(read(base / 'group_complete.json')['status'] == 'RAW_COMPLETE', 'group not sealed')
        results.append(dict(group_id=group, wave=spec['wave'], valid=448, missing=0, invalid=0, duplicates=0,
            truncated=truncations, eos=448-truncations, generated_tokens=tokens,
            worker_elapsed_seconds_sum=total_elapsed, peak_worker_allocated_bytes=peak_allocated,
            peak_worker_reserved_bytes=peak_reserved))
        print(group, 'validated 448', 'truncated', truncations, flush=True)
    closure = read(OUT / 'global_coverage.json')
    check(closure['status'] == 'RAW_COMPLETE_8064' and len(closure['groups']) == 18, 'global closure')
    check(len(read(OUT / 'wave1_complete.json')['groups']) == 6
        and len(read(OUT / 'wave2_complete.json')['groups']) == 18, 'wave barrier receipts')
    first = remote['output/wave1_complete.json']['modified']
    second = min(v['modified'] for k,v in remote.items() if k.startswith('output/attempts/formal4-wave2/workers/') and k.endswith('/environment.json'))
    check(first <= second, 'wave2 starts before wave1 seal')
    latest = read(ROOT.parent / '20261104T084300Z/monitor/latest.json')
    fmt = '%Y-%m-%d %H:%M:%S'
    hours = (datetime.datetime.strptime(latest['trainingEndTime'],fmt)-datetime.datetime.strptime(latest['trainingStartTime'],fmt)).total_seconds()/3600
    report = dict(status='FULL_RAW_AUDIT_COMPLETE', audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        job_id=4451506, task_id=5026023, total_records=len(canonical), expected_records=8064,
        truncated=sum(x['truncated'] for x in results), missing=0, invalid=0, duplicates=0,
        runtime_failures=0, observed_oom=0, environments_checked=96, environment=json.loads(next(iter(signatures))),
        groups=results, phase1_sealed_at=first, first_wave2_environment_at=second,
        platform_start=latest['trainingStartTime'],platform_end=latest['trainingEndTime'],platform_hours=hours,
        requested_gpu_hours_platform=8*hours, requested_gpu_hours_generation_launcher=closure['allocated_gpu_hours'],
        bootstrap_elapsed_seconds=read(ROOT/'terminal_readback/bootstrap/complete.json')['elapsed_seconds'],
        peak_memory_scope='per-worker maximum; not simultaneous per-card peak',
        model_revision='UNVERIFIED_OSS_COPY',target_gold_loaded=False,scoring_performed=False,
        extraction_status='DEFERRED_TO_SCORING_GATE',raw_root=str(OUT),cloud_raw_root=CLOUD,
        download=read(ROOT/'download_complete.json'))
    (ROOT/'final_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (ROOT/'canonical_local_index.jsonl').open('w') as stream:
        for item in canonical:stream.write(json.dumps(item,ensure_ascii=False)+'\n')
    with (ROOT/'group_coverage.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    print(json.dumps({k:report[k] for k in ['status','total_records','truncated','requested_gpu_hours_platform']}))


if __name__ == '__main__':
    main()
