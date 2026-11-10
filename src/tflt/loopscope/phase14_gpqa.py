"""Frozen Phase14 GPQA protocol; no torch, gold access, or cloud operations."""
import copy
import json
import re
from pathlib import Path

EOS_IDS = [151645, 151643]
MAX_NEW_TOKENS = 8192
MAX_LENGTH = 262144
GROUPS = ('CE', 'SP', 'FROB')
GPQA_ID_PREFIX = 'github:idavidrein/gpqa@56686c06f5e19865c153de0fdb11be3890014df7:dataset/gpqa_main.csv:'
PROMPT = ('Answer the following multiple-choice science question. Explain your reasoning,\n'
          'then end with exactly one line: Final answer: X, where X is A, B, C, or D.\n\n'
          '{question}\n\nA. {choice_0}\nB. {choice_1}\nC. {choice_2}\nD. {choice_3}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_pool(path):
    """Reuse shuffled text without importing historical runtime dependencies."""
    pool = json.loads(Path(path).read_text())
    require(pool.get('target_gold_loaded') is False and pool.get('engineering_synthetic') is False,
            'requires original gold-free formal pool')
    require(pool.get('dataset_revision') == '56686c06f5e19865c153de0fdb11be3890014df7',
            'GPQA source revision differs')
    source = pool['rows']
    require(len(source) == 448, 'requires Main448')
    rows = []
    for i, row in enumerate(source):
        require(row['identity'] == GPQA_ID_PREFIX + str(i) and row['source_index'] == i,
                'original identity/order differs')
        require(not {'gold', 'gold_letter', 'answer', 'correct', 'score', 'target',
                     'option_source_indices'}.intersection(row), 'label-bearing input field')
        require(row['task'] == 'gpqa_main' and row['choice_labels'] == list('ABCD')
                and len(row['choices']) == 4, 'GPQA choices differ')
        rows.append({key: copy.deepcopy(row[key]) for key in
                     ('identity', 'source_index', 'task', 'question', 'choices', 'choice_labels')})
    return rows


def prepare_row(row, tokenizer):
    require(len(row['choices']) == 4 and all(isinstance(x, str) and x.strip()
            for x in row['choices']), 'four nonempty choices required')
    require(isinstance(row['question'], str) and row['question'].strip(), 'empty question')
    message = PROMPT.format(question=row['question'], **{
        'choice_'+str(i): value for i, value in enumerate(row['choices'])})
    messages = [{'role': 'user', 'content': message}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    require(tokenizer.encode(prompt, add_special_tokens=False) == ids, 'chat token mismatch')
    require(ids and len(ids) + MAX_NEW_TOKENS <= MAX_LENGTH, 'untruncated context overflow')
    return {**row, 'user_message': message, 'prompt': prompt, 'input_ids': ids,
            'displayed_choice_indices': list(range(4))}


def parse_final_answer(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    match = re.fullmatch(r'Final answer:[ \t]*([A-D])\.?', lines[-1]) if lines else None
    return match.group(1) if match else None


def termination(tokens, limit=MAX_NEW_TOKENS):
    require(isinstance(tokens, list) and tokens and len(tokens) <= limit,
            'invalid generated token count')
    require(all(type(token) is int and token >= 0 for token in tokens), 'invalid token IDs')
    require(not any(t in EOS_IDS for t in tokens[:-1]), 'generation continued past EOS')
    eos = tokens[-1] in EOS_IDS
    require(eos or len(tokens) == limit, 'incomplete generation')
    return {'generated_tokens': len(tokens), 'stop_reason': 'eos' if eos else 'length',
            'truncated': not eos}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def persist_record(root, attempt_id, worker_id, record):
    base = Path(root)/'groups'/record['group_id']/'attempts'/attempt_id/'workers'/str(worker_id)
    path = base/'records'/('%03d.jsonl' % record['source_index'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    require(json.loads(path.read_text()) == record, 'record readback differs')
    write_json(base/'progress'/('%03d.json' % record['source_index']), {
        'source_index': record['source_index'], 'identity': record['identity'],
        'record': str(path), 'status': 'RECORD_CLOSED_AND_READ_BACK'})
    return path


def seal_group(root, group, rows, attempts):
    """Validate complete raw membership before any gold access; retain failed files."""
    require(group in GROUPS, 'unknown group')
    by_index = {row['source_index']: row for row in rows}
    require(len(by_index) == 448, 'Main448 expected')
    records, invalid, duplicates = {}, [], []
    base = Path(root)/'groups'/group
    for attempt in attempts:
        for path in sorted((base/'attempts'/attempt/'workers').glob('*/records/*.jsonl')):
            try:
                record = json.loads(path.read_text())
                index = record['source_index']
                row = by_index[index]
                require(record['schema'] == 'loopscope.phase14.gpqa.raw.v1'
                    and record['status'] == 'OK' and record['mode'] == 'formal'
                    and record['group_id'] == group and record['identity'] == row['identity']
                    and record['input_token_ids'] == row['input_ids']
                    and record['target_gold_loaded'] is False, 'record contract mismatch')
                require(isinstance(record['generated_text'], str), 'missing text')
                stop = termination(record['generated_token_ids'])
                require(all(record[k] == v for k, v in stop.items()), 'termination mismatch')
                if index in records:
                    duplicates.append(str(path))
                else:
                    records[index] = {'identity': row['identity'], 'source_index': index,
                        'record': str(path), 'answer': parse_final_answer(record['generated_text']),
                        **stop}
            except (ValueError, KeyError, TypeError, OSError) as exc:
                invalid.append({'path': str(path), 'exception': type(exc).__name__})
    missing = sorted(set(by_index)-set(records))
    summary = {'group_id': group, 'expected': 448, 'valid': len(records),
        'missing_indices': missing, 'invalid': invalid, 'duplicate_paths': duplicates,
        'complete': not missing and not duplicates, 'target_gold_loaded': False,
        'extracted': sum(r['answer'] is not None for r in records.values())}
    return summary, [records[i] for i in sorted(records)]
