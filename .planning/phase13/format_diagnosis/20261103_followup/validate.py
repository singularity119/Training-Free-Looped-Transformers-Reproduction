"""Focused checks and independently reconstructed diagnostic totals."""
import json
from collections import Counter
from pathlib import Path
import re
from diagnose import classify, parse_payload, ARMS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=ROOT.parent/'资产/报告/phase13/format_diagnosis_20261103_followup'
options=[{'label':'A','text':'left winger'},{'label':'B','text':'right winger'}]
def c(text,status='invalid_answer',stratum='logiqa2',truncated=False):
    return classify({'raw_completion':text,'stratum':stratum,'truncated':truncated},
                    {'extraction':{'extraction_status':status}}, options)
assert c('Answer: A')['recoverable_value']=='A'
assert c('Answer: **True**.','invalid_answer','boolean_expressions')['recoverable_value']=='True'
assert c('So the answer is (B) right winger. ✅','ambiguous_letter_text','tracking_shuffled_objects_five_objects')['recoverable_value']=='B'
assert c('Answer: (B)\nFinal answer: **(B)**','ambiguous_final')['category']=='same_answer_format_disagreement'
assert c('Answer: (A)\nFinal answer: (B)','ambiguous_final')['category']=='conflicting_explicit_answers'
assert c('Answer: (A) right winger.','ambiguous_letter_text')['category']=='conflicting_explicit_answers'
assert c('Still computing and then','no_explicit_final',truncated=True)['category']=='truncated_no_supported_final'
assert c('Final answer: None of the above.\nAnswer: B','ambiguous_final')['category']=='unresolved_payload'
assert c('A: (B) right winger','no_explicit_final')['category']=='unresolved_no_supported_final'

scan=json.loads((HERE/'scan.json').read_text())
assert len(scan)==3840 and len({(r['identity'],r['cell_key']) for r in scan})==3840
assert sum(r['category']!='frozen_success' for r in scan)==2226
classification=json.loads((OUT/'classification.json').read_text())
assert len(classification)==2226
for r in json.loads((OUT/'counts.json').read_text()):
    part=[x for x in classification if x['cell_key']==r['arm'] and
          ('GPQA' if x['stratum']=='gpqa_main' else 'LogiQA' if x['stratum']=='logiqa2' else 'BBH')==r['benchmark']]
    assert len(part)==r['failure_total']
    for category,n in Counter(x['diagnostic_category'] for x in part).items():
        assert r[category]==n

# Re-read every claimed candidate line; validation does not reselect candidates.
candidate_lines=0
for r in scan:
    lines=json.loads(Path(r['raw_record']).read_text())['raw_completion'].splitlines()
    for ev in r['candidates']:
        assert lines[ev['line_number']-1]==ev['line']
        candidate_lines+=1

inspection={'same_answer_format_disagreements':[],'truncated_failures':[],
            'manual_conflict_contexts':[],'successful_text_outside_public_option_domain':[]}
for r in scan:
    raw=json.loads(Path(r['raw_record']).read_text())
    if r['category']=='same_answer_format_disagreement':
        inspection['same_answer_format_disagreements'].append({k:r[k] for k in ['identity','panel_index','cell_key','raw_record','candidates']})
    if r['truncated'] and r['category']!='frozen_success':
        lines=raw['raw_completion'].splitlines()
        inspection['truncated_failures'].append({'identity':r['identity'],'panel_index':r['panel_index'],'arm':r['cell_key'],
            'category':r['category'],'raw_record':r['raw_record'],'candidates':r['candidates'],
            'answer_related_lines':[{'line_number':i+1,'line':line} for i,line in enumerate(lines) if re.search(r'final answer|answer:|correct answer|answer is|\\boxed',line,re.I)],
            'last_500_chars':raw['raw_completion'][-500:]})
    ex=raw['extraction']
    if ex['extraction_status']=='ok' and ex.get('kind')=='text':
        assert r['stratum'] not in ['gpqa_main','logiqa2','boolean_expressions']
        inspection['successful_text_outside_public_option_domain'].append({'identity':r['identity'],'panel_index':r['panel_index'],
            'arm':r['cell_key'],'raw_record':r['raw_record'],'extraction':ex,'raw_tail':raw['raw_completion'][-700:]})
for r in json.loads((HERE/'manual_conflict_review.json').read_text())['reviews']:
    lines=json.loads(Path(r['raw_record']).read_text())['raw_completion'].splitlines()
    inspection['manual_conflict_contexts'].append({**r,'exact_lines':[{'line_number':i,'text':lines[i-1]} for i in r['raw_completion_line_numbers']]})
assert len(inspection['same_answer_format_disagreements'])==37
assert len(inspection['successful_text_outside_public_option_domain'])==9
assert len(inspection['manual_conflict_contexts'])==15
assert len(inspection['truncated_failures'])==44

checked=json.loads((OUT/'posthoc_candidate_check.json').read_text())
expected={(r['identity'],r['cell_key']):r['recoverable_value'] for r in scan if r['category'] in ['clear_format_variant','same_answer_format_disagreement'] and not r['truncated']}
assert len(checked)==len(expected)==2145
for r in checked:
    assert expected[r['identity'],r['arm']]==r['candidate']
    assert r['candidate_correct']==(r['candidate']==r['gold'])
assert sum(r['candidate_correct'] for r in checked)==1803
assert not (OUT/'inspection_evidence.json').exists()
(OUT/'inspection_evidence.json').write_text(json.dumps(inspection,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'status':'OK','focused_cases':9,'scanned':3840,'failures':2226,
    'candidate_lines_verified':candidate_lines,'manual_eos_reviews':28,'manual_conflict_reviews':15,
    'same_label_format_disagreements':37,'truncated_failures':44,'successful_unmapped_text':9,
    'posthoc_completed_candidates':2145,'candidate_correct':1803,'candidate_wrong':342},indent=2))
