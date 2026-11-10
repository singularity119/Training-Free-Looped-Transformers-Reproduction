#!/usr/bin/env python3
"""Post-hoc explicit-final-choice extraction; stdlib only, no new inference."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import unicodedata

GROUPS = ('CE', 'SP', 'FROB')
VERSION = 'EXPLICIT_FINAL_CHOICE_POSTHOC_V2'


def require(value, message):
    if not value:
        raise ValueError(message)


def strict(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    match = re.fullmatch(r'Final answer:[ \t]*([A-D])\.?', lines[-1]) if lines else None
    return match.group(1) if match else None


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def unwrap(text):
    text = text.strip().strip('`').strip()
    text = re.sub(r'\*\*|__', '', text)
    text = re.sub(r'^#{1,6}\s*', '', text)
    text = text.strip('$').strip()
    return text


def candidate(body, choices, explicit=False):
    body = unwrap(body)
    boxed = re.fullmatch(r'\\boxed\s*\{\s*(.*?)\s*\}\s*[.!。]?', body)
    if boxed:
        body = unwrap(boxed.group(1))
    latex = re.fullmatch(r'\\(?:text|mathrm|mathbf)\s*\{\s*([A-D])\s*\}', body)
    if latex:
        body = latex.group(1)
    letter = re.fullmatch(r'(?:[Oo]ption\s+)?(?:\(([A-D])\)|\[([A-D])\]|([A-D]))[.!。]?', body)
    if letter:
        return next(x for x in letter.groups() if x), 'BOXED_LETTER' if boxed else 'LETTER'
    matches = [i for i, choice in enumerate(choices) if normalize(body) == normalize(choice)]
    if len(matches) == 1:
        return 'ABCD'[matches[0]], 'EXACT_OPTION_TEXT'
    labeled = re.fullmatch(r'(?:\(([A-D])\)|\[([A-D])\]|([A-D]))\s*[.:：)\-–—]?\s+(.+)', body)
    if labeled:
        answer = next(x for x in labeled.groups()[:3] if x)
        suffix = labeled.group(4)
        if normalize(suffix) == normalize(choices['ABCD'.index(answer)]):
            return answer, 'LETTER_PLUS_EXACT_OPTION_TEXT'
        ambiguous = (re.search(r'\b[A-D]\b', suffix) or
            re.search(r'\b(?:or|either|if|maybe|perhaps|probably|uncertain|might|could)\b', suffix.lower()))
        if explicit and not ambiguous and (labeled.group(1) or labeled.group(2)
                or body[len(answer):].lstrip().startswith(('.', ':', '：', '-', '–', '—'))):
            return answer, 'LETTER_PLUS_EXPLANATION'
    return None, 'AMBIGUOUS_OPTION_TEXT' if matches else 'UNSUPPORTED_FINAL_FORM'


def extract(text, choices):
    """Only explicit answer markers or the final standalone answer surface."""
    preserved = strict(text)
    if preserved is not None:
        return {'prediction': preserved, 'reason': 'STRICT_PRESERVED', 'evidence_types': ['STRICT_PRESERVED']}
    lines = [unwrap(line) for line in text.splitlines() if unwrap(line)]
    if not lines:
        return {'prediction': None, 'reason': 'EMPTY_OUTPUT', 'evidence_types': []}
    marker = re.compile(r'^(?:(?:the\s+)?(?:final|correct)\s+answer|the\s+answer|answer|最终答案|答案)'
                        r'\s*(?::|：|\bis\b)\s*(.*?)\s*$', re.IGNORECASE)
    marked = [(i, marker.fullmatch(line)) for i, line in enumerate(lines) if marker.fullmatch(line)]
    finals = [(i, match) for i, match in marked if re.match(r'^(?:the\s+)?final\s+answer|^最终答案', lines[i], re.I)]
    selected = finals[-1] if finals else (marked[-1] if marked and marked[-1][0] >= len(lines)-2 else None)
    if selected:
        index, match = selected
        body = match.group(1)
        multiline = not body and index == len(lines)-2
        if multiline:
            body = lines[-1]
        answer, kind = candidate(body, choices, explicit=True)
        # Only the final section is relevant; later independent competing choice
        # or answer marker makes that section unresolved.
        for trailing in lines[index+1:] if not multiline else []:
            other = marker.fullmatch(trailing)
            other_answer, _ = candidate(other.group(1) if other else trailing, choices, explicit=bool(other))
            if other_answer is not None and other_answer != answer:
                return {'prediction': None, 'reason': 'CONFLICTING_FINAL_CHOICES', 'evidence_types': []}
            if other and other_answer is None:
                answer = None
        return {'prediction': answer,
                'reason': ('MULTILINE_FINAL_MARKER' if multiline else 'EXPLICIT_'+kind) if answer else 'UNSUPPORTED_OR_MULTIPLE_EXPLICIT_ANSWER',
                'evidence_types': ['FINAL_SECTION']}
    terminal = re.sub(r'^(?:Therefore|Thus|Hence|So)[,:]\s*', '', lines[-1])
    answer, kind = candidate(terminal, choices)
    if answer is not None:
        return {'prediction': answer, 'reason': 'TERMINAL_'+kind, 'evidence_types': ['FINAL_LINE']}
    return {'prediction': None, 'reason': 'NO_EXPLICIT_FINAL_CHOICE', 'evidence_types': []}


def surface(text, choices):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return 'empty'
    last = lines[-1]
    clean = unwrap(last)
    body = re.sub(r'^(?:(?:the\s+)?(?:final|correct)\s+answer|answer)\s*(?::|is)\s*', '', clean, flags=re.I)
    if '\\boxed' in last:
        return 'boxed_wrapper'
    if re.match(r'^(?:\([A-D]\)|[A-D])[.:：\-–—]\s*\S', body):
        return 'letter_plus_suffix'
    if re.search(r'\*\*|__|`|^#{1,6}\s', last):
        return 'markdown'
    if re.fullmatch(r'[\(\[]\s*[A-D]\s*[\)\]][.!]?', body):
        return 'parentheses'
    if sum(normalize(body) == normalize(choice) for choice in choices) == 1:
        return 'exact_option_text'
    if body != clean:
        return 'last_line_starts_final_marker'
    if '\\' in last:
        return 'latex'
    return 'no_marker'


def strict_failure_reason(text, result):
    if result['prediction'] is None:
        if result['reason'] in ('CONFLICTING_FINAL_CHOICES', 'UNSUPPORTED_OR_MULTIPLE_EXPLICIT_ANSWER'):
            return 'ambiguous_or_unsupported_final'
        return 'no_explicit_final_choice'
    if 'EXACT_OPTION_TEXT' in result['reason']:
        return 'answer_text'
    if result['reason'] == 'MULTILINE_FINAL_MARKER':
        return 'multiline_final_marker'
    if '\\boxed' in text:
        return 'boxed'
    if re.search(r'\*\*|__|`|^\s*#{1,6}\s', text, re.MULTILINE):
        return 'markdown'
    if re.search(r'[\(\[]\s*[A-D]\s*[\)\]]', text):
        return 'parentheses_or_brackets'
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any(strict(line) is not None for line in lines[:-1]):
        return 'final_answer_not_last_line'
    if result['reason'].startswith('TERMINAL_'):
        return 'standalone_terminal_choice'
    return 'final_marker_variation'


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def category(prediction, gold):
    return 'U' if prediction is None else ('C' if prediction == gold else 'W')


def run(config):
    output = Path(config['output'])
    output.mkdir(parents=True, exist_ok=False)
    oldroot = Path(config['oldscore_root'])
    extractions, keys = [], set()
    common_ids = None
    for group in GROUPS:
        root = Path(config['roots'][group])
        inputs = read_jsonl(root/'inputs/panel.jsonl')
        rows = json.loads((oldroot/(group+'_extraction_sealed.json')).read_text())['records']
        require(len(inputs) == len(rows) == 448, '448 input/extraction records required')
        by_id = {row['identity']: row for row in inputs}
        require(len(by_id) == 448 and {r['identity'] for r in rows} == set(by_id), 'identity membership mismatch')
        if common_ids is None:
            common_ids = set(by_id)
        require(set(by_id) == common_ids, 'group membership differs')
        for row in rows:
            item = by_id[row['identity']]
            raw = json.loads(Path(row['record']).read_text())
            require(raw['identity'] == row['identity'] and raw['source_index'] == item['source_index']
                    and raw['group_id'] == group and raw['status'] == 'OK'
                    and raw['input_token_ids'] == item['input_ids'], 'raw identity/input mismatch')
            old_prediction = strict(raw['generated_text'])
            require(old_prediction == row['answer'], 'old strict extraction does not reproduce')
            result = extract(raw['generated_text'], item['choices'])
            key = (group, row['identity'])
            require(key not in keys, 'duplicate pair')
            keys.add(key)
            extractions.append({'group_id': group, 'identity': row['identity'],
                'source_index': row['source_index'], 'raw_record': row['record'],
                'old_prediction': old_prediction, **result,
                'old_U_surface': surface(raw['generated_text'], item['choices']) if old_prediction is None else None,
                'strict_failure_reason': strict_failure_reason(raw['generated_text'], result)
                    if old_prediction is None else None,
                'strict_conflict': old_prediction is not None and result['prediction'] != old_prediction,
                'truncated': raw['truncated'], 'generated_tokens': raw['generated_tokens']})
    require(len(keys) == 1344, '1344 pair barrier incomplete')
    require(not any(row['strict_conflict'] for row in extractions), 'strict parsed predictions must be preserved')
    write_jsonl(output/'extractions_sealed.jsonl', extractions)
    write_json(output/'seal.json', {'status': 'ALL_1344_REEXTRACTIONS_SEALED',
        'parser': VERSION, 'sealed_at': datetime.now(timezone.utc).isoformat(),
        'records': 1344, 'target_gold_loaded': False, 'inference_performed': False,
        'posthoc': True, 'old_results_modified': False})
    # All predictions are frozen before opening previously scored gold-bearing rows.
    old_scored = read_jsonl(oldroot/'scored_records.jsonl')
    old_by_key = {(r['group_id'], r['identity']): r for r in old_scored}
    require(len(old_scored) == len(old_by_key) == 1344 and set(old_by_key) == keys,
            'old scored membership mismatch')
    counts = {group: Counter() for group in GROUPS}
    reasons = {group: Counter() for group in GROUPS}
    remaining = {group: Counter() for group in GROUPS}
    surfaces = {group: Counter() for group in GROUPS}
    scored = []
    for row in extractions:
        group = row['group_id']
        old = old_by_key[(group, row['identity'])]
        require(old['prediction'] == row['old_prediction'] and old['gold'] in 'ABCD'
                and old['category'] == category(row['old_prediction'], old['gold']), 'old score mismatch')
        state = category(row['prediction'], old['gold'])
        counts[group]['old_'+old['category']] += 1
        counts[group][state] += 1
        counts[group]['strict_conflicts'] += row['strict_conflict']
        if row['old_prediction'] is None:
            surfaces[group][row['old_U_surface']] += 1
            reasons[group][row['strict_failure_reason']] += 1
            if state != 'U':
                counts[group]['recovered_'+state] += 1
        if state == 'U':
            remaining[group][row['reason']] += 1
            counts[group]['remaining_U_truncated'] += row['truncated']
        scored.append({**row, 'new_category': state, 'old_category': old['category']})
    summary = {'status': 'REPARSED_AND_SCORED', 'parser': VERSION, 'posthoc': True,
               'inference_performed': False, 'old_results_modified': False, 'groups': {}}
    for group in GROUPS:
        c = counts[group]
        require(c['C']+c['W']+c['U'] == 448, 'new denominator mismatch')
        summary['groups'][group] = {'N': 448, 'old_strict': {k: c['old_'+k] for k in 'CWU'},
            **{k: c[k] for k in 'CWU'}, 'C_over_N': c['C']/448,
            'C_plus_U_over_N': (c['C']+c['U'])/448, 'extraction_rate': (c['C']+c['W'])/448,
            'recovered_correct': c['recovered_C'], 'recovered_wrong': c['recovered_W'],
            'strict_conflicts': c['strict_conflicts'], 'old_U_reason_counts': dict(reasons[group]),
            'old_U_surface_counts': dict(surfaces[group]),
            'remaining_U_reason_counts': dict(remaining[group]),
            'remaining_U_truncated': c['remaining_U_truncated']}
    write_jsonl(output/'scored_records.jsonl', scored)
    write_json(output/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()))
