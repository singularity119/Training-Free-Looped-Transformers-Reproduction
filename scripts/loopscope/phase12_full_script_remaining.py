"""Script-only signed integer/bracket matching; no semantic decisions/gold."""
import argparse
import json
import re
from pathlib import Path
from phase12_v2_extract import read, write, RULE

HEADER=re.compile(r'(?im)^[ \t✅✔✓#>*]*(?:(?:final\s+)?answer\s*[*]*\s*(?::|is\b)|(?:so[, ]+)?(?:the\s+)?(?:final\s+)?answer\s+is\s*:)\s*([^\n]*)')

def payload(s,kind):
    s=s.strip().replace('**','').replace('`','').strip(' ✅✔✓$')
    s=re.sub(r'[.!。✅✔✓\s]+$','',s).strip()
    box=re.fullmatch(r'\\boxed\{(.*)\}',s)
    if box:s=box[1].strip()
    if kind=='signed_integer':
        s=re.sub(r'\s*\(without commas\)\s*$','',s).replace('−','-')
        if re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)',s):return str(int(s.replace(',','')))
    elif kind=='bracket_sequence':
        if re.fullmatch(r'[)\]}>\s]+',s):return ' '.join(s.split()) if all(len(v)==1 for v in s.split()) else ' '.join(c for c in s if not c.isspace())
        if re.fullmatch(r'(?i)(?:empty(?: string)?|nothing|\(empty(?: string)?\)|""|\'\')',s):return ''
    return None

def match(row):
    s=row['output'];kind=row['answer_spec']['kind'];c=[];bad=False
    for m in HEADER.finditer(s):
        v=payload(m[1],kind)
        if v is None:bad=True
        else:c.append((m.start(),m.end(),v))
    end=len(s.rstrip());start=s.rfind('\n',0,end)+1
    v=payload(s[start:end],kind)
    if v is not None:c.append((start,end,v))
    terminal=[x for x in c if not s[x[1]:].strip(' \t\n.✅✔✓*')]
    ok=bool(terminal) and not bad and len({x[2] for x in c})==1
    chosen=terminal[-1] if ok else (0,len(s),None)
    return dict(id=row['id'],rule_version=RULE,selected_kind=kind if ok else None,selected_value=chosen[2],type='CLEAR_FORMAT_SAFE_FINAL' if ok else 'SCRIPT_ONLY_UNMATCHED',reason='All explicit marked integer/bracket declarations agree with a complete terminal declaration; only rendered formatting normalized.' if ok else 'Deterministic matcher found no single consistent supported terminal declaration; no semantic adjudication under latest user instruction.',evidence_start=chosen[0],evidence_end=chosen[1],evidence=s[chosen[0]:chosen[1]],method='deterministic_format_safe' if ok else 'deterministic_script_only_unmatched',reviewer='phase12_full_script_remaining')

def synthetic():
    for s,kind,v in [('Final answer: **38,556**','signed_integer','38556'),('Final Answer: **−340**','signed_integer','-340'),('Answer: -39960 (without commas)','signed_integer','-39960'),('Final answer: `}` `]`','bracket_sequence','} ]'),('Answer: **nothing**','bracket_sequence','')]:
        d=match(dict(id='S',output=s,answer_spec=dict(kind=kind)));assert d['selected_value']==v,(s,d)
    for s in ['Answer: 1\nAnswer: 2','Maybe 3','Answer: 5 or 6']:
        assert match(dict(id='S',output=s,answer_spec=dict(kind='signed_integer')))['selected_value'] is None

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();synthetic()
    rows=read(a.root/'review/pending_signed_integer.jsonl')+read(a.root/'review/pending_bracket_sequence.jsonl')
    result=[match(r) for r in rows];write(a.root/'review/parent_script_only_decisions.jsonl',result)
    print(dict(n=len(result),matched=sum(d['selected_value'] is not None for d in result),unmatched=sum(d['selected_value'] is None for d in result),synthetic='passed'))
