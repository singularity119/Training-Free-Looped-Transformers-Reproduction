"""Phase12 final-choice v1 prediction only. No scoring data or old decisions."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import re

from tflt.loopscope.phase12_followup_scoring_knowledge import _integer, _normalize_text, _unwrap


MARKER = re.compile(
    r'^(?:(?:so|thus|hence|therefore)[, :]+)?(?:'
    r'(?:the\s+)?(?:(?:final|correct|best)\s+)?(?:answer|choice|option)\s*(?:is\b|[:：])\s*'
    r'|final\s+answer\s+(?=\\boxed|\$)'
    r'|(?:i|we)\s+(?:choose|select|pick)\s+|(?:最终答案|答案|故选|选择)\s*[:：]?\s*)(.*)$', re.I)
HEADING = re.compile(r'^(?:the\s+)?(?:final(?:\s+(?:answer|solution|input|code|implementation|result|arrangement))?|'
                     r'(?:correct\s+)?answer|最终(?:答案|结果|代码|安排))\s*(?::|$|\bin\b|\bis\b)', re.I)
CORRECTION = re.compile(r'\b(?:correction|actually|instead|reconsider|retract|correcting|previous (?:answer|choice|solution)|'
                        r'on second thought|upon rechecking|my mistake|revised|corrected)\b|更正|改为|之前.{0,12}有误', re.I)
REPLACEMENT = re.compile(r"(?i)\b(?:let me (?:fix|implement|optimize|simplify|rewrite|provide|write)|"
                         r"i(?: will|'ll) (?:output|use|provide|submit)|here(?: is|'s) (?:the |my )?(?:complete |full |corrected |revised |optimized )?(?:solution|implementation|code)|"
                         r"final (?:version|attempt)|this is not a proper solution)\b|最终(?:方案|输出|输入|代码)|我(?:选择|将输出)")
REOPEN = re.compile(r'(?mi)^\s*(?:[*#> ]*)?(?:wait\b|actually\b|hold on\b|however\b|but\b|let(?: us| me|\x27s)\b|'
                    r'on second thought\b|alternatively\b|maybe\b|we need to\b|不对|等等|重新考虑|但(?:是)?[，,])')
WITHDRAW = re.compile(r'(?i)\b(?:i give up|no (?:valid )?solution exists|this (?:answer|code|solution|approach) (?:is (?:wrong|invalid|incomplete)|does not work)|'
                      r'let me (?:rethink|reconsider|fix|start over)|answer (?:is|should be) (?:actually|instead))\b|我放弃|没有(?:合法)?解|答案有误|重新推导')
VERIFY = re.compile(r"(?i)^(?:verification|verify|trace|walkthrough|dry run|example|complexity|time complexity|space complexity|"
                    r"explanation|proof of correctness|let(?:'s| us| me) (?:verify|trace|test)|检查|验证|复杂度|解释|说明)\b|^(?:验证|检查|复杂度|说明)")
NONCOMMIT = re.compile(r'(?i)^(?:if\b|assuming\b|suppose\b|maybe\b|perhaps\b|not\b|either\b|for example\b|'
                       r'if the answer|i (?:cannot|can\x27t) (?:choose|answer)|如果|假设|可能|例如|不是)')
DEMO = re.compile(r'(?i)(?:\b(?:sample|example|pseudo[- ]?code|draft|template|skeleton|starter code)\b|示例|草稿)')
FENCE = re.compile(r'(?m)^[ \t]*(`{3,}|~{3,})[ \t]*([\w+-]*)[ \t]*(?:[✅✔✓][ \t]*)?\r?$')
LAYOUT = re.compile(r'^(?:[\s_*#`~=$\-–—]+|\\[\[\]()])$')
TRAILING_EOS = re.compile(r'(?:\s*(?:<\|im_end\|>|<\|endoftext\|>))+\s*$')


@dataclass
class Candidate:
    start: int
    end: int
    value: object
    kind: str
    strength: str
    issue: str | None = None


def clean(text):
    text = re.sub(r'^\s*(?:#{1,6}\s+|>\s+|[-*]\s+|[✅✔✓]\s*)+', '', text.strip())
    return text.replace('**', '').replace('__', '').strip().strip('`').strip(' ✅✔✓')


def option_payload(payload, options):
    text = clean(payload)
    text = re.sub(r'^(?:therefore|thus)\s+', '', text, flags=re.I)
    if NONCOMMIT.search(text):
        return None, 'noncommitment'
    labels = 'ABCDEFGHIJ'[:len(options)]
    unwrapped = _unwrap(text)
    label_reason = re.fullmatch(r'(?:option\s+)?\(?([A-J])\)?[, ]+\s*(?:because|since)\b.*', unwrapped, re.I)
    if label_reason and label_reason[1].upper() in labels:
        return label_reason[1].upper(), 'label_with_explanation'
    direct = re.fullmatch(r'(?:option\s+)?(?:\(([A-J])\)|\[([A-J])\]|([A-J]))[.)。]?', unwrapped, re.I)
    if direct:
        selected = next(x for x in direct.groups() if x).upper()
        return (selected, 'option_label') if selected in labels else (None, 'out_of_option_domain')
    for variant in (text, _unwrap(text, strip_parentheses=False)):
        normalized = _normalize_text(variant.strip('“”"'))
        matches = [label for label, option in zip(labels, options) if _normalize_text(option) == normalized]
        if len(matches) == 1:
            return matches[0], 'unique_option_text'
        if len(matches) > 1:
            return None, 'nonunique_option_text'
    label_text = re.fullmatch(r'(?:option\s+)?(?:\(([A-J])\)|\[([A-J])\]|([A-J])[.):：]|([A-J])(?=\s))\s*(.+)',
                              unwrapped, re.I)
    if label_text:
        selected = next(x for x in label_text.groups()[:4] if x).upper()
        suffix = label_text[5].strip()
        if selected not in labels:
            return None, 'out_of_option_domain'
        suffix = re.split(r'\s+(?:because|since)\s+|\s+[–—]\s+(?=because\b)', suffix, maxsplit=1, flags=re.I)[0]
        if _normalize_text(suffix.strip('()“”"')) == _normalize_text(options[labels.index(selected)]):
            return selected, 'consistent_label_and_option_text'
        if re.match(r'(?i)^(?:because|since)\b', suffix):
            return selected, 'label_with_explanation'
        return None, 'unmatched_or_conflicting_label_text'
    if re.match(r'(?i)^(?:(?:either|maybe|option)\s+)?\(?[A-J]\)?\s*(?:/|or|and)\s*\(?[A-J]\)?\b', unwrapped):
        return None, 'multiple_options_in_commitment'
    return None, 'no_unique_option'


def scalar_payload(payload, benchmark, options):
    if benchmark == 'supergpqa':
        return option_payload(payload, options)
    surface = clean(payload).rstrip('。')
    parsed = _integer(surface)
    if parsed['extraction_status'] == 'ok':
        return parsed['value'], 'decimal_integer'
    # A committed single numeric answer outside the frozen decimal domain
    # remains a decided answer and fails the same integer EM predicate.
    unwrapped = _unwrap(surface)
    if re.fullmatch(r'[+−-]?\d+(?:[./]\d+)?|\\(?:d?frac)\s*\{[+-]?\d+\}\s*\{\d+\}', unwrapped):
        return {'invalid_native_integer':unwrapped}, 'committed_noncanonical_number'
    return None, parsed['extraction_status']


def balanced_end(text, start):
    """Read a brace/bracket expression, ignoring delimiters in string literals."""
    pairs = {'{': '}', '[': ']', '(': ')'}
    stack = []
    quote = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char in pairs:
            stack.append(pairs[char])
        elif char in '})]':
            if not stack or stack.pop() != char:
                return None
            if not stack:
                return index + 1
    return None


def boxed(text):
    for match in re.finditer(r'\\boxed\s*\{', text):
        depth = 1
        for index in range(match.end(), len(text)):
            depth += (text[index] == '{') - (text[index] == '}')
            if depth == 0:
                yield match.start(), index+1, text[match.end():index]
                break
        else:
            yield match.start(), len(text), None


def substantive_lines(text):
    return [(m.start(), m.end(), clean(m[0])) for m in re.finditer(r'[^\r\n]+', text)
            if clean(m[0]) and not LAYOUT.fullmatch(clean(m[0]))]


def tail_issue(tail, truncated, structure=False):
    lines = [line for _,_,line in substantive_lines(tail) if line not in ('"',"'")]
    if not lines:
        return None
    tail = '\n'.join(lines)
    if WITHDRAW.search(tail):
        return 'withdrawn_or_incomplete_after_answer'
    if truncated:
        return 'substantive_text_after_truncated_answer'
    verification = structure and (VERIFY.match(lines[0]) or re.search(r'(?i)^(?:this (?:solution|code|arrangement) (?:works|handles|satisfies)|all (?:constraints|conditions) (?:are|hold))', lines[0]))
    if verification:
        return None
    if REOPEN.search(tail) or CORRECTION.search(tail):
        return 'reconsideration_after_answer'
    if len(tail) > 750 or len(tail.splitlines()) > 9:
        return 'extended_reasoning_after_answer'
    return None


def scalar(text, benchmark, options, truncated):
    lines = substantive_lines(text)
    if not lines:
        return None, 'empty_answer_region', []
    events = []
    for index, (start, end, line) in enumerate(lines):
        marker = MARKER.fullmatch(line)
        header_only = re.fullmatch(r'(?i)(?:the )?(?:final (?:answer|result)|answer|最终答案)\s*[:：]?',line)
        if not marker and not header_only:
            continue
        payload = marker[1] if marker else ''
        if not payload and index+1 < len(lines):
            _, end, payload = lines[index+1]
            # Repeated heading: the actual next commitment is handled in its
            # own iteration, without creating a fictitious opposing answer.
            if MARKER.fullmatch(payload) or HEADING.fullmatch(payload):
                continue
            if benchmark == 'aime2025':
                boxes = list(boxed(payload))
                if len(boxes)==1 and boxes[0][2] is not None and re.search(r'=\s*\\boxed',payload):
                    payload = boxes[0][2]
        value, reason = scalar_payload(payload, benchmark, options)
        events.append(Candidate(start, end, value, reason, 'explicit', reason if value is None else None))

    for start, end, payload in boxed(text):
        if any(x.start <= start and x.end >= end for x in events):
            continue
        value, reason = scalar_payload(payload or '', benchmark, options)
        events.append(Candidate(start, end, value, reason, 'box',
                                'unclosed_box' if payload is None else reason if value is None else None))

    start, end, last = lines[-1]
    if not any(x.start <= start and x.end >= end for x in events):
        last = re.sub(r'^(?:therefore|thus|hence|so)[, :]+', '', last, flags=re.I)
        value, reason = scalar_payload(last, benchmark, options)
        option_list_tail = len(lines)>1 and bool(re.match(r'^[A-J][).:]\s', lines[-2][2]))
        if value is not None and not option_list_tail:
            bare_letter = benchmark == 'supergpqa' and reason == 'option_label'
            if not (truncated and bare_letter and len(lines)>1):
                events.append(Candidate(start, end, value, reason, 'terminal'))
    events.sort(key=lambda x: (x.end, x.start))
    if not events:
        return None, 'no_supported_final_commitment', []
    final = events[-1]
    if final.issue:
        return None, final.issue, events
    if final.strength == 'box' and tail_issue(text[final.end:], truncated):
        return None, tail_issue(text[final.end:], truncated), events
    if final.strength == 'box' and not truncated:
        tail = substantive_lines(text[final.end:])
        if tail and not any(x.strength == 'explicit' and x.value == final.value for x in events):
            return None, 'box_followed_by_prose', events
    if final.strength == 'explicit':
        issue = tail_issue(text[final.end:], truncated)
        if issue:
            return None, issue, events

    prior = [x for x in events[:-1] if x.strength == 'explicit' and x.value != final.value
             and (x.value is not None or x.issue in ('unmatched_or_conflicting_label_text','multiple_options_in_commitment','nonunique_option_text','out_of_option_domain'))]
    if prior:
        transition = text[prior[-1].end:final.start]
        if not (CORRECTION.search(transition) and final.strength == 'explicit'):
            return None, 'competing_explicit_commitments', events
    # Two different boxed answers on the same final line are competing, unlike
    # earlier boxed values in derivations on separate lines.
    if final.strength == 'box' and any(x.strength == 'box' and x.value != final.value
                                    and '\n' not in text[x.end:final.start] for x in events[:-1]):
        return None, 'competing_boxes_same_line', events
    return final, final.kind, events


def literal_value(fragment):
    fragment = fragment.strip()
    assignment = re.match(r'^\w+\s*=\s*', fragment)
    if assignment:
        fragment = fragment[assignment.end():]
    try:
        value = ast.literal_eval(fragment)
    except (SyntaxError, ValueError, TypeError):
        try:
            value = json.loads(fragment)
        except json.JSONDecodeError:
            return None
    if isinstance(value, (dict, list, tuple, set)):
        return repr(value)
    return None


def grid_value(fragment):
    try:
        value = json.loads(fragment)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict) and isinstance(value.get('solution'), dict) and value['solution']:
        return value['solution']
    if isinstance(value, dict) and value and all(re.fullmatch(r'House \d+', key) for key in value):
        return value
    return None


def table_value(lines, spec):
    cells = [[clean(cell) for cell in line.strip().strip('|').split('|')] for line in lines]
    header = cells[0]
    columns = spec['columns']
    if len(header) != 1+len(columns) or header[0].casefold() != 'house':
        return None
    mapping = {column.casefold():column for column in columns}
    if set(x.casefold() for x in header[1:]) != set(mapping):
        return None
    if len(cells) != spec['houses']+2 or not all(re.fullmatch(r':?-{2,}:?', x) for x in cells[1]):
        return None
    values = {}
    for row in cells[2:]:
        if len(row) != len(header) or not all(row):
            return None
        house = re.fullmatch(r'(?:House\s+)?(\d+)', row[0], re.I)
        if not house or f'House {int(house[1])}' in values:
            return None
        values[f'House {int(house[1])}'] = {mapping[col.casefold()]:cell for col, cell in zip(header[1:], row[1:])}
    return values if set(values) == {f'House {n}' for n in range(1,spec['houses']+1)} else None


def fenced_regions(text):
    open_fence = None
    for match in FENCE.finditer(text):
        if open_fence is None:
            open_fence = match
        elif not match[2] and match[1][0] == open_fence[1][0] and len(match[1]) >= len(open_fence[1]):
            yield open_fence.start(), match.end(), open_fence[2].lower(), text[open_fence.end()+1:match.start()].rstrip('\r\n')
            open_fence = None
    if open_fence and (open_fence[2] or text[open_fence.end():].strip()):
        yield open_fence.start(), len(text), open_fence[2].lower(), None


def structure_context(text, start):
    before = substantive_lines(text[max(0, start-420):start])
    context = before[-1][2] if before else ''
    if HEADING.match(context) or REPLACEMENT.search(context) or re.search(r'(?i)\b(?:final(?:ize|izing)?|corrected|revised)\b|最终|更正', context):
        return 'explicit'
    if DEMO.search(context) and not re.search(r'(?i)\b(?:here is|solution|satisfies)\b', context):
        return 'example'
    return 'structural'


def code_like(fragment):
    try:
        tree = ast.parse(fragment)
    except SyntaxError:
        return False
    return any(not isinstance(node, ast.Expr) or isinstance(node.value, ast.Call) for node in tree.body)


def structured(text, benchmark, spec, truncated):
    events = []
    regions = list(fenced_regions(text))
    for start,end,language,fragment in regions:
        strength = structure_context(text, start)
        if fragment is None:
            events.append(Candidate(start,end,None,'unclosed_fence',strength,'unclosed_fence'))
            continue
        if benchmark == 'livecodebench':
            value = fragment if (language in ('python','py','python3') and fragment.strip()) or (not language and code_like(fragment)) else None
            kind = 'complete_code_block'
        elif benchmark == 'autologi':
            value,kind = literal_value(fragment),'complete_literal_block'
        else:
            value,kind = grid_value(fragment),'complete_grid_block'
        if value is not None:
            events.append(Candidate(start,end,value,kind,strength))
        elif strength == 'explicit' or (benchmark != 'livecodebench' and fragment.lstrip().startswith(('{','['))):
            events.append(Candidate(start,end,None,kind,strength,'unreadable_native_answer'))

    if benchmark == 'livecodebench' and not regions and not truncated and code_like(text):
        events.append(Candidate(0,len(text),text.rstrip('\r\n'),'whole_output_python','structural'))
    if benchmark != 'livecodebench':
        covered = -1
        for match in re.finditer(r'(?mi)^[ \t]*(?:(?:final (?:answer|input|solution)|answer|最终答案)\s*[:：]\s*)?(?:\w+\s*=\s*)?([\[{])', text):
            opening = match.start(1)
            if opening < covered or any(a <= opening < z for a,z,_,_ in regions):
                continue
            end = balanced_end(text, opening)
            strength = structure_context(text, opening)
            if end is None:
                if strength == 'explicit' or truncated:
                    events.append(Candidate(opening,len(text),None,'unclosed_structure',strength,'unclosed_structure'))
                continue
            covered = end
            fragment = text[opening:end]
            value = literal_value(fragment) if benchmark == 'autologi' else grid_value(fragment)
            if value is not None:
                events.append(Candidate(opening,end,value,'bare_native_structure',strength))
            elif strength == 'explicit':
                events.append(Candidate(opening,end,None,'bare_native_structure',strength,'unreadable_native_answer'))
        if benchmark == 'zebralogic':
            # A standalone, intact solution field can be located even when the
            # surrounding prose field makes the wrapper invalid JSON.
            for match in re.finditer(r'(?m)^[ \t]*"solution"\s*:\s*(\{)', text):
                start = match.start(1)
                end = balanced_end(text,start)
                if end is None or any(x.start <= start < x.end and x.value is not None for x in events):
                    continue
                value = grid_value(text[start:end])
                if value is not None:
                    wrapper = re.match(r'[ \t\r\n]*\}[ \t\r\n]*(?:```[ \t]*)?', text[end:])
                    end += wrapper.end() if wrapper else 0
                    events.append(Candidate(start,end,value,'complete_solution_field','explicit'))
            for match in re.finditer(r'(?m)(?:^[ \t]*\|[^\r\n]+(?:\r?\n|$)){3,}', text):
                if any(a <= match.start() < z for a,z,_,_ in regions):
                    continue
                value = table_value(match[0].splitlines(), spec)
                if value is not None:
                    events.append(Candidate(match.start(),match.end(),value,'verbatim_markdown_grid',structure_context(text,match.start())))

    events.sort(key=lambda x: (x.end,x.start))
    candidates = [x for x in events if x.strength != 'example']
    if not candidates:
        return None, 'no_completed_native_answer', events
    final = candidates[-1]
    if final.issue:
        return None, final.issue, events
    issue = tail_issue(text[final.end:], truncated,structure=True)
    if issue:
        return None, issue, events
    different = [x for x in candidates[:-1] if x.value is not None and x.value != final.value]
    if different:
        earlier = different[-1]
        transition = text[earlier.end:final.start]
        if (final.strength != 'explicit' or earlier.strength == 'explicit') and not (CORRECTION.search(transition) or REPLACEMENT.search(transition)):
            return None, 'multiple_structural_answers', events
    return final, final.kind, events


def predict(text, benchmark, spec, options, truncated):
    eos = TRAILING_EOS.search(text)
    if eos:
        text = text[:eos.start()]
    if benchmark in ('aime2025','supergpqa'):
        candidate, reason, events = scalar(text, benchmark, options, truncated)
    else:
        candidate, reason, events = structured(text, benchmark, spec, truncated)
    focus = candidate or (events[-1] if events else None)
    start,end = (focus.start,focus.end) if focus else (max(0,len(text)-450),len(text))
    return {'prediction':candidate.value if candidate else None,'reason':reason,'method':'automatic_v1',
            'support_start':start,'support_end':end,'support_line_start':text.count('\n',0,start)+1,
            'support_line_end':text.count('\n',0,end)+1,
            'events':[{'start':x.start,'end':x.end,'kind':x.kind,'strength':x.strength,'issue':x.issue}
                      for x in events]}
