"""GPQA18 fresh acquisition: frozen inputs, legacy operators, grouped raw files.

No scoring, gold reader, cloud submission, or automatic retry lives here.
"""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import time

from .phase13_runner import GPQA_ID_PREFIX, require

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
LEGACY_MODEL_DIR = "/data/oss_bucket_0/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507"
OSS_REVISION = "UNVERIFIED_OSS_COPY"
EOS_IDS = [151645, 151643]
MAX_NEW_TOKENS = 8192
MAX_LENGTH = 262144
GROUPS = (
    ("Native", None, "native", None, 1),
    ("LoopK2", 2, "loop", None, 1),
    ("C2", 2, "current_t", .5, 1),
    ("A", 2, "gap_limited", .5, 1),
    ("B", 2, "joint_head", 1, 1),
    ("B-MN", 2, "own_counterfactual_matched_norm", 1, 1),
    ("K2_fixed_t0_lambda0.1", 2, "fixed_t0", .1, 2),
    ("K2_fixed_t0_lambda0.5", 2, "fixed_t0", .5, 2),
    ("K2_fixed_t0_lambda0.9", 2, "fixed_t0", .9, 2),
    ("K2_current_t_lambda0.1", 2, "current_t", .1, 2),
    ("K2_current_t_lambda0.9", 2, "current_t", .9, 2),
    ("LoopK3", 3, "loop", None, 2),
    ("K3_fixed_t0_lambda0.1", 3, "fixed_t0", .1, 2),
    ("K3_fixed_t0_lambda0.5", 3, "fixed_t0", .5, 2),
    ("F3", 3, "fixed_t0", .9, 2),
    ("K3_current_t_lambda0.1", 3, "current_t", .1, 2),
    ("K3_current_t_lambda0.5", 3, "current_t", .5, 2),
    ("K3_current_t_lambda0.9", 3, "current_t", .9, 2),
)
PROMPT = ("What is the correct answer to this question:{question}\nChoices:\n"
          "(A) {option_A}\n(B) {option_B}\n(C) {option_C}\n(D) {option_D}\n"
          "Let's think step by step, then end your response with exactly one line in the form "
          "Final answer: (X), where X is the letter of the correct option.")


def load_contract(manifest_path, prompt_path):
    manifest = json.loads(Path(manifest_path).read_text())
    actual = [(g['group_id'], g['k'], g['policy'],
               g.get('strength', g.get('lambda0', g.get('gamma'))), g['wave'])
              for g in manifest['groups']]
    require(actual == list(GROUPS), "18-group membership/order/recipe differs")
    source = manifest.get('model_source', 'exact_snapshot')
    require(source in ('exact_snapshot', 'existing_phase13_oss'), 'unknown model source')
    revision = OSS_REVISION if source == 'existing_phase13_oss' else REVISION
    if source == 'existing_phase13_oss':
        require(manifest.get('model_dir') == LEGACY_MODEL_DIR,
                'existing Phase13 OSS model path differs')
        require(manifest.get('tokenizer_revision') == OSS_REVISION,
                'existing OSS tokenizer revision must remain unverified')
    else:
        require(manifest.get('tokenizer_revision', REVISION) == REVISION,
                'exact snapshot tokenizer revision differs')
    expected = dict(model=MODEL, revision=revision, population=448, total_pairs=8064,
        model_dtype="bfloat16", window_inclusive=[18, 21], cache_strategy="first",
        decode_mode="full", iteration_mode="block", strategy="damped_euler",
        alpha=1, beta=0, max_new_tokens=8192, do_sample=False, num_beams=1,
        batch_size=1, model_seed=20261104, option_shuffle_seed=20261008)
    require(all(manifest.get(k) == v for k, v in expected.items()), "frozen contract differs")
    require(Path(prompt_path).read_text().removesuffix('\n') == PROMPT, "exact prompt differs")
    return manifest


def cells(manifest):
    return {g['group_id']: dict(g, model=MODEL, revision=manifest['revision'],
        tokenizer_revision=manifest.get('tokenizer_revision', manifest['revision']),
        model_source=manifest.get('model_source', 'exact_snapshot'),
        h=None if g['k'] is None else 1/g['k'],
        window_inclusive=None if g['k'] is None else [18, 21], cache_strategy="first",
        decode_mode="full", dtype="bfloat16", batch_size=1) for g in manifest['groups']}


def load_rows(pool_path):
    """Reuse already shuffled text, never open the source CSV or sealed mapping."""
    pool = json.loads(Path(pool_path).read_text())
    require(pool.get('target_gold_loaded') is False and pool.get('engineering_synthetic') is False,
            "requires original gold-free formal pool")
    require(pool.get('dataset_revision') == '56686c06f5e19865c153de0fdb11be3890014df7',
            "GPQA source revision differs")
    source = pool['rows']
    require(len(source) == 448, "requires Main448")
    rows = []
    for i, row in enumerate(source):
        require(row['identity'] == GPQA_ID_PREFIX + str(i) and row['source_index'] == i,
                "original identity/order differs")
        require(not {'gold', 'gold_letter', 'answer', 'correct', 'score', 'target',
                     'option_source_indices'}.intersection(row), "label-bearing input field")
        require(row['task'] == 'gpqa_main' and row['choice_labels'] == list('ABCD')
                and len(row['choices']) == 4, "GPQA choices differ")
        rows.append({key: copy.deepcopy(row[key]) for key in
                     ('identity', 'source_index', 'task', 'question', 'choices', 'choice_labels')})
    return rows


def prepare_row(row, tokenizer):
    message = PROMPT.format(question=row['question'], **dict(zip(
        ('option_A', 'option_B', 'option_C', 'option_D'), row['choices'])))
    messages = [{'role': 'user', 'content': message}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    require(tokenizer.encode(prompt, add_special_tokens=False) == ids, "chat text/token mismatch")
    require(ids and len(ids) + MAX_NEW_TOKENS <= MAX_LENGTH, "untruncated context overflow")
    return dict(row, user_message=message, prompt=prompt, input_ids=ids,
                displayed_choice_indices=list(range(4)))


def assignments(rows, manifest, wave, world_size=1, rank=0, pairs=None):
    require(wave in (1, 2) and world_size > 0 and 0 <= rank < world_size, "invalid wave/shard")
    work = [(row, g['group_id']) for g in manifest['groups'] if g['wave'] == wave for row in rows]
    if pairs is not None:
        selected = {(p['source_index'], p['group_id']) for p in pairs}
        require(selected and len(selected) == len(pairs), "empty/duplicate selected pairs")
        allowed = {(r['source_index'], g) for r, g in work}
        require(selected <= allowed, "selected pairs outside wave")
        work = [(r, g) for r, g in work if (r['source_index'], g) in selected]
    return work[rank::world_size]


def make_runtime(cell):
    if cell['policy'] in ('native', 'loop'):
        return None
    if cell['policy'] in ('fixed_t0', 'current_t'):
        from .phase11_runtime import Phase11Runtime
        return Phase11Runtime(cell['policy'], cell['k'], cell['strength'])
    from .phase13_runtime import Phase13Runtime
    return Phase13Runtime(cell['group_id'], detailed=False)


def loop_config(cell, runtime, window=(18,22)):
    from tflt.config import LoopConfig
    require(cell['policy'] != 'native', "Native has no loop wrapper")
    return LoopConfig(model_alias=MODEL, window=(window[0], window[1]-1), k=cell['k'],
        iteration_mode='block', strategy='damped_euler', alpha=1., beta=0.,
        cache_strategy='first', decode_mode='full', residual_transform=runtime)


def generation_config(model, limit=8192):
    require(0 < limit <= 8192, "invalid generation budget")
    config = copy.deepcopy(model.generation_config)
    config.update(do_sample=True, num_beams=1, repetition_penalty=1.0, use_cache=True,
                  max_new_tokens=limit, eos_token_id=EOS_IDS, pad_token_id=151643,
                  temperature=None, top_p=None, top_k=None)
    return config


def acquire(torch, model, tokenizer, row, cell, layer_calls_class, limit=8192, window=(18,22)):
    from tflt.wrapper import looped_model
    from .phase11_adapter import generation_forward_context
    from .phase11_accuracy import termination
    from .phase11_runtime import Phase11Runtime, validate_calls
    ids = row['input_ids']
    runtime = make_runtime(cell)
    manager = nullcontext() if cell['policy'] == 'native' else looped_model(model, loop_config(cell, runtime, window))
    config = generation_config(model, limit)
    inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
    calls = layer_calls_class(model, window)
    try:
        with manager, generation_forward_context(model, runtime, row['identity'], ids,
                attention_mask=[1]*len(ids), special_ids=tokenizer.all_special_ids,
                pad_token_id=151643) as lifecycle:
            generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       generation_config=config,use_model_defaults=False)[0].tolist()
        require(generated[:len(ids)] == ids, "generation changed prompt")
        output = generated[len(ids):]
        proof = calls.validate({'arm': 'Native' if cell['policy'] == 'native' else 'Loop',
                                'k': cell['k']}, lifecycle)
        proof.update(residual_transform=type(runtime).__name__ if runtime else None,
                     spectral_runtime_created=runtime is not None,
                     direction_fitting_enabled=runtime is not None,
                     prefill_count=lifecycle['prefill_count'], decode_count=lifecycle['decode_count'],
                     cache_growth_closed=True,
                     last_cache_length=lifecycle['forwards'][-1]['cache_length_after'])
        if isinstance(runtime, Phase11Runtime):
            validate_calls(runtime)
            diagnostics = dict(runtime.summary(), bank_released=not runtime.directions,
                decode_refits=sum(c['direction_fit_t'] is not None for c in runtime.calls
                                  if c['forward_kind'] == 'decode'))
        else:
            diagnostics = runtime.summary() if runtime else {'status': 'NO_RESIDUAL_CALLBACK'}
        return dict(raw_completion=tokenizer.decode(output, skip_special_tokens=True),
            generated_text_with_special_tokens=tokenizer.decode(output, skip_special_tokens=False),
            generated_token_ids=output, effective_generation_config=config.to_dict(),
            runtime_evidence=proof, diagnostics=diagnostics,
            extraction_status='DEFERRED_TO_SCORING_GATE', **termination(output, EOS_IDS, limit))
    finally:
        calls.close()


def write_json(path, value):
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload)


def readback(path, tries=4, delay=.25):
    """Bounded visibility retry; malformed existing output fails immediately."""
    for attempt in range(tries):
        try:
            return json.loads(Path(path).read_text())
        except FileNotFoundError:
            if attempt == tries-1:
                raise
            time.sleep(delay)


def persist_record(root, attempt_id, worker_id, record):
    base = Path(root) / 'groups' / record['group_id'] / 'attempts' / attempt_id / 'workers' / str(worker_id)
    path = base / 'records' / ('%03d.jsonl' % record['source_index'])
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload)
    require(readback(path) == record, "closed raw record readback differs")
    write_json(base / 'progress' / ('%03d.json' % record['source_index']), {
        'source_index': record['source_index'], 'identity': record['identity'], 'record': str(path),
        'status': 'RECORD_CLOSED_AND_READ_BACK'})
    return path


def seal_group(root, group, rows, attempts):
    """First valid attempt in explicit order wins, without inspecting answer quality."""
    base = Path(root) / 'groups' / group
    canonical, invalid, duplicates = {}, [], []
    by_index = {r['source_index']: r for r in rows}
    for attempt in attempts:
        for path in sorted((base / 'attempts' / attempt).glob('workers/*/records/*.jsonl')):
            try:
                r = readback(path)
                i = r['source_index']
                expected = by_index[i]
                require(r['group_id'] == group and r['identity'] == expected['identity']
                    and r['status'] == 'OK' and r['target_gold_loaded'] is False, 'identity/status mismatch')
                require(r['prompt'] == expected['prompt'] and r['input_token_ids'] == expected['input_ids'],
                        'actual input differs')
                from .phase11_accuracy import termination
                stop = termination(r['generated_token_ids'], EOS_IDS, 8192)
                require(r['generated_token_count'] == len(r['generated_token_ids'])
                        and r['end_reason'] == stop['end_reason'], 'invalid generation closure')
                require(isinstance(r['raw_completion'], str), 'raw text missing')
                if i in canonical:
                    duplicates.append(str(path))
                else:
                    canonical[i] = {'source_index': i, 'identity': r['identity'],
                        'path': str(path), 'truncated': stop['truncated']}
            except (ValueError, KeyError, TypeError) as exc:
                invalid.append({'path': str(path), 'reason': str(exc)})
    missing = sorted(set(by_index) - set(canonical))
    result = dict(group_id=group, expected=len(rows), valid=len(canonical), missing=missing,
        invalid=invalid, ignored_duplicate_paths=duplicates,
        truncated=sum(x['truncated'] for x in canonical.values()),
        extraction_status='DEFERRED_TO_SCORING_GATE', target_gold_loaded=False)
    # Incomplete snapshots live under the fresh attempt, leaving final names free.
    write_json(base / 'attempts' / attempts[-1] / 'coverage.json', result)
    if not missing and len(rows) == 448:
        with (base / 'index.jsonl').open('x', encoding='utf-8') as stream:
            for i in sorted(canonical):
                stream.write(json.dumps(canonical[i], ensure_ascii=False) + '\n')
        write_json(base / 'coverage.json', result)
        write_json(base / 'group_complete.json', dict(result, status='RAW_COMPLETE'))
    return result
