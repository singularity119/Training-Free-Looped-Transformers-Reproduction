"""Post-hoc format attribution only; scan phase never reads gold."""
import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
ASSET = ROOT.parent / '资产'
SEALED = ROOT / '.planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl'
ARMS = ['Native', 'LoopK2', 'C2', 'A', 'B', 'B-MN']


def readjl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def norm(s):
    s = unicodedata.normalize('NFKC', html.unescape(s))
    s = s.replace('**', '').replace('__', '').replace('`', '').replace('$', '')
    s = ''.join(ch for ch in s if unicodedata.category(ch) not in ['So', 'Cf'] and ch != '\ufe0f')
    s = re.sub(r'\\boxed\{([^{}]+)\}', r'\1', s)
    s = re.sub(r'\\text\{([^{}]+)\}', r'\1', s)
    s = re.sub(r'^\s*[#>*•-]+\s*', '', s)
    return ' '.join(s.split()).strip()


def clean(s):
    return norm(s).strip(' .,!;:。！；，').strip()


def parse_payload(payload, options, literal):
    p = clean(payload)
    if literal:
        if p.casefold() in ['true', 'false']:
            return {'value': p.capitalize(), 'mechanism': 'literal_typography'}
        return {'value': None, 'mechanism': 'unmapped_literal'}
    labels = {o['label'] for o in options}
    texts = defaultdict(list)
    for o in options:
        texts[clean(o['text']).casefold()].append(o['label'])
    m = re.match(r'^\(?([A-Z])\)?(?=$|[\s.:)\-])(?:[).:]\s*|\s+|$)(.*)$', p)
    if m and m[1] in labels:
        label, rest = m[1], clean(m[2]).lstrip('-: ').strip()
        if not rest:
            return {'value': label, 'mechanism': 'bare_or_parenthesized_letter'}
        matches = texts.get(rest.casefold(), [])
        if label in matches:
            return {'value': label, 'mechanism': 'letter_and_matching_option_text'}
        if matches:
            return {'value': None, 'conflict_values': [label]+matches, 'mechanism': 'letter_text_conflict'}
        return {'value': None, 'leading_letter': label, 'mechanism': 'letter_with_unmapped_commentary'}
    matches = texts.get(p.casefold(), [])
    if len(matches) == 1:
        return {'value': matches[0], 'mechanism': 'exact_option_text'}
    return {'value': None, 'mechanism': 'unmapped_payload'}


def candidates(text, options, literal):
    lines = text.splitlines()
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    if not nonempty:
        return []
    last = nonempty[-1]
    paragraph_start = last
    while paragraph_start > 0 and lines[paragraph_start-1].strip():
        paragraph_start -= 1
    result = []
    for i, line in enumerate(lines):
        n = norm(line)
        marker = re.match(r'^(?:final\s+answer\s*[:：]|answer\s*[:：]|so\s+the\s+answer\s+is\s+)(.*)$', n, re.I)
        if not marker:
            marker = re.search(r'\bSo the answer is\s+(.+)$', n)
        if not marker and i >= paragraph_start:
            marker = re.match(r'^(?:(?:therefore|thus|so)[,:]?\s+)?(?:the\s+)?(?:correct\s+|final\s+)?answer\s+is\s*[:：]?\s*(.*)$', n, re.I)
        if marker:
            payload, evidence = marker[1], 'explicit_answer_marker'
        elif i == last:
            payload, evidence = n, 'standalone_last_line'
            parsed = parse_payload(payload, options, literal)
            if parsed.get('value') is None:
                continue
        else:
            continue
        result.append({'line_number': i+1, 'line': line, 'payload': payload,
                       'evidence': evidence, **parse_payload(payload, options, literal)})
    return result


def classify(raw, sealed, options):
    cs = candidates(raw['raw_completion'], options, raw['stratum'] == 'boolean_expressions')
    values = sorted({c['value'] for c in cs if c.get('value') is not None} |
                    {v for c in cs for v in c.get('conflict_values', [])})
    unknown = sum(c.get('value') is None and not c.get('conflict_values') for c in cs)
    status = sealed['extraction']['extraction_status']
    if status in ['ok', 'unique_valid']:
        category = 'frozen_success'
    elif len(values) > 1:
        category = 'conflicting_explicit_answers'
    elif unknown:
        category = 'unresolved_payload'
    elif len(values) == 1:
        category = 'same_answer_format_disagreement' if status == 'ambiguous_final' else 'clear_format_variant'
    elif raw['truncated']:
        category = 'truncated_no_supported_final'
    else:
        category = 'unresolved_no_supported_final'
    return {'category': category, 'recoverable_value': values[0] if category in ['clear_format_variant', 'same_answer_format_disagreement'] else None,
            'candidate_values': values, 'unknown_payload_count': unknown, 'candidates': cs}


def scan():
    panel = readjl(ROOT / '.planning/phase13/gate_a/panel.jsonl')
    wanted = {p['identity'] for p in panel}
    pool = json.loads((ASSET / '数据/phase13/gate_c/restored_20261102/instruct-pool.json').read_text())['rows']
    inputs = {p['identity']: p for p in pool if p['identity'] in wanted}
    for name in ['logiqa2', 'bbh']:
        for p in readjl(ASSET / f'数据/phase12/gate_a_20261026T0910Z/package/inference/{name}.jsonl'):
            if p['identity'] in wanted:
                inputs[p['identity']] = p
    assert len(inputs) == 640
    rows = []
    for s in readjl(SEALED):
        raw = json.loads(Path(s['raw_record']).read_text())
        assert raw['identity'] == s['identity'] and raw['cell_key'] == s['cell_key']
        inp = inputs[s['identity']]
        if s['stratum'] == 'gpqa_main':
            options = [{'label': a, 'text': b} for a, b in zip(inp['choice_labels'], inp['choices'])]
        elif s['stratum'] == 'logiqa2':
            options = [{'label': a, 'text': b} for a, b in zip('ABCD', inp['options'])]
        else:
            options = inp['answer_spec'].get('options', [])
        rows.append({k: s[k] for k in ['identity', 'panel_index', 'stratum', 'cell_key', 'truncated', 'raw_record']} |
                    {'original_status': s['extraction']['extraction_status'], 'options': options,
                     **classify(raw, s, options)})
    assert len(rows) == 3840
    assert sum(r['category'] != 'frozen_success' for r in rows) == 2226
    dest = HERE / 'scan.json'
    assert not dest.exists(), 'preserve prior scan'
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
    summary = Counter((r['stratum'], r['category']) for r in rows)
    print(json.dumps([{'stratum': k[0], 'category': k[1], 'n': v} for k,v in sorted(summary.items())], indent=2))


if __name__ == '__main__':
    scan()
