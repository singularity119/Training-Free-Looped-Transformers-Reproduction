"""Summarize frozen format diagnosis; optional second-stage gold check."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ASSET = ROOT.parent / '资产'
OUT = ASSET / '报告/phase13/format_diagnosis_20261103_followup'
ARMS = ['Native', 'LoopK2', 'C2', 'A', 'B', 'B-MN']


def write(name, data):
    path = OUT / name
    assert not path.exists(), 'preserve prior artifacts'
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def csvwrite(name, data):
    with (OUT / name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        for r in data:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v for k,v in r.items()})


def benchmark(stratum):
    return 'GPQA' if stratum == 'gpqa_main' else 'LogiQA' if stratum == 'logiqa2' else 'BBH'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rows = json.loads((HERE / 'scan.json').read_text())
    eos = json.loads((HERE / 'manual_eos_review.json').read_text())['records']
    review = {(r['panel_index'], r['cell_key']): r for r in eos}
    conflicts = json.loads((HERE / 'manual_conflict_review.json').read_text())
    # Verify manual exact text references against original raw bytes.
    for r in eos:
        lines = json.loads(Path(r['raw_record']).read_text())['raw_completion'].splitlines()
        for ev in r['evidence']:
            assert lines[ev['line_number']-1] == ev['exact_text']
    counts = Counter()
    mechanisms = Counter()
    classified = []
    for r in rows:
        c = r['category']
        if c == 'frozen_success':
            continue
        if c in ['clear_format_variant', 'same_answer_format_disagreement']:
            final = 'truncated_with_candidate' if r['truncated'] else 'format_recognizable_completed'
        elif c == 'unresolved_no_supported_final':
            m = review[r['panel_index'], r['cell_key']]
            if m['review_status'] == 'no_final_answer':
                final = 'no_completed_final'
            elif r['stratum'] == 'date_understanding':
                final = 'format_recognizable_completed'
            else:
                final = 'unresolved'
        elif c == 'truncated_no_supported_final':
            final = 'truncated_without_supported_final'
        elif c == 'conflicting_explicit_answers':
            final = 'genuine_conflict'
        else:
            final = 'unresolved'
        counts[benchmark(r['stratum']), r['cell_key'], final] += 1
        raw = json.loads(Path(r['raw_record']).read_text())
        ps = raw['extraction'].get('final_payloads', [])
        tags = []
        if r['stratum'] == 'logiqa2' and ps and all(re.fullmatch(r'\s*[A-D]\s*',p) for p in ps):
            tags.append('all_strict_payloads_bare_letter')
        candidate_text = '\n'.join(c['line'] for c in r['candidates'])
        if '**' in candidate_text or '__' in candidate_text or '`' in candidate_text:
            tags.append('markdown_in_answer_lines')
        if '✅' in candidate_text:
            tags.append('checkmark_in_answer_lines')
        for tag in tags:
            mechanisms[benchmark(r['stratum']), tag] += 1
        classified.append({**r, 'diagnostic_category': final, 'mechanism_tags_nonexclusive': tags})
    categories = ['format_recognizable_completed','truncated_with_candidate','truncated_without_supported_final',
                  'no_completed_final','genuine_conflict','unresolved']
    table = []
    for b in ['GPQA','LogiQA','BBH']:
        for arm in ARMS:
            item = {'benchmark': b, 'arm': arm}
            item.update({c: counts[b,arm,c] for c in categories})
            item['failure_total'] = sum(item[c] for c in categories)
            table.append(item)
    write('classification.json', classified)
    csvwrite('classification.csv', [{k:v for k,v in r.items() if k not in ['options','candidates']} for r in classified])
    write('counts.json', table)
    csvwrite('counts.csv', table)
    write('mechanisms.json', [{'benchmark': k[0], 'tag': k[1], 'n': v} for k,v in sorted(mechanisms.items())])
    # Save attribution fully before accessing gold. The candidates below are
    # exactly the completed machine-recoverable v1 subset, not manual extras.
    eligible = [r for r in rows if r['category'] in ['clear_format_variant','same_answer_format_disagreement'] and not r['truncated']]
    assert len(eligible) == 2145
    gold_path = ASSET / '报告/phase13/gate_d_20261103T0215/gold_mapping.json'
    write('posthoc_gold_access.json', {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
          'source': str(gold_path), 'frozen_scan': str(HERE/'scan.json'),
          'rules': str(HERE/'RULES.md'), 'scope_note': str(HERE/'PREGOLD_REVIEW.md'),
          'eligible_completed_candidates': len(eligible), 'manual_extras_scored': False,
          'historically_blind': False, 'changes_to_primary_scoring': False})
    gold = {r['identity']:r['target'].strip('()') for r in json.loads(gold_path.read_text())['mapping']}
    checked = [{'identity':r['identity'], 'panel_index':r['panel_index'], 'stratum':r['stratum'],
                'arm':r['cell_key'], 'candidate':r['recoverable_value'], 'gold':gold[r['identity']],
                'candidate_correct':r['recoverable_value']==gold[r['identity']], 'raw_record':r['raw_record']} for r in eligible]
    write('posthoc_candidate_check.json', checked)
    csvwrite('posthoc_candidate_check.csv', checked)
    check_table=[]
    for b in ['GPQA','LogiQA','BBH']:
        for arm in ARMS:
            subset=[r for r in checked if benchmark(r['stratum'])==b and r['arm']==arm]
            check_table.append({'benchmark':b,'arm':arm,'completed_candidates':len(subset),
                                'candidate_correct':sum(r['candidate_correct'] for r in subset),
                                'candidate_wrong':sum(not r['candidate_correct'] for r in subset)})
    write('posthoc_candidate_counts.json',check_table)
    csvwrite('posthoc_candidate_counts.csv',check_table)
    # Deterministic examples: first panel/arm per stratum/final category.
    examples=[]
    for key in sorted({(r['stratum'],r['diagnostic_category']) for r in classified}):
        subset=sorted([r for r in classified if (r['stratum'],r['diagnostic_category'])==key],key=lambda r:(r['panel_index'],ARMS.index(r['cell_key'])))
        r=subset[0]
        examples.append({**r,'raw_completion':json.loads(Path(r['raw_record']).read_text())['raw_completion']})
    write('examples.json',examples)
    totals=Counter(r['diagnostic_category'] for r in classified)
    assert sum(totals.values())==2226
    print(json.dumps({'classification':totals,'candidate_counts':check_table,'mechanisms':[{'benchmark':k[0],'tag':k[1],'n':v} for k,v in mechanisms.items()]},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
