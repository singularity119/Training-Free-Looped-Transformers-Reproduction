"""Seal all Gate D blind decisions, then perform authorized full scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
from phase12_full_prepare import dump, E, REPO, INPUT
from phase12_v2_extract import read, write, stamp, RULE
from phase12_v2_score import validate
from tflt.loopscope.phase12_pipeline import load_inputs, COUNTS, CELLS, BENCHMARKS
from tflt.loopscope.phase12_scoring import score

FILES=('auto.jsonl','literal_script_only_decisions.jsonl','word_decisions.jsonl','choice_decisions.jsonl','parent_script_only_decisions.jsonl')

def validate_script(row,decision):
    assert decision['method'].startswith('deterministic_')
    check=dict(decision)
    if decision['selected_value'] is None:check['type']='NO_COMMITMENT'
    validate(row,check)

def native_score(extraction,target,row):
    # Frozen word-sequence contract normalizes whitespace, preserving native
    # tokens. The old synthetic helper's [A-Za-z]+ restriction rejects native
    # apostrophe/ampersand tokens; it is not a scientific normalization rule.
    if row['benchmark']=='bbh' and row['answer_spec']['kind']=='word_sequence':
        gold=' '.join(str(target).strip().removesuffix('.').split())
        if not gold:raise ValueError('empty source word sequence')
        return dict(extraction_status=extraction['extraction_status'],correct=extraction['extraction_status']=='ok' and extraction['kind']=='word_sequence' and extraction['value']==gold,verification_status='COMPARED_NATIVE_WORD_SEQUENCE')
    return score(extraction,target,row)

def seal(root):
    blind={r['id']:r for r in read(root/'blind/all.jsonl')}
    decisions=[]
    for file in [root/'review'/name for name in FILES]:
        decisions+=read(file)
    indexed={r['id']:r for r in decisions}
    assert len(indexed)==len(decisions) and set(indexed)==set(blind),dict(pending=len(set(blind)-set(indexed)),duplicates=len(decisions)-len(indexed))
    for k,row in blind.items():validate_script(row,indexed[k])
    write(root/'sealed/new_decisions.jsonl',[indexed[k] for k in sorted(indexed)])
    dump(root/'sealed/extraction_seal.json',dict(utc=stamp(),new=26792,reused_nonmath=13623,reused_math=2500,total=42915,review_pending=0,rule_version=RULE,gold_access=False,new_method='script-only by user amendment',decision_files=list(FILES),historical_manual_new_decisions_excluded=['integer_decisions.jsonl','bracket_short_decisions.jsonl','literal_decisions.jsonl'],types=dict(Counter(d['type'] for d in decisions)),methods=dict(Counter(d['method'] for d in decisions))))

def scoring(root):
    seal=json.loads((root/'sealed/extraction_seal.json').read_text())
    assert seal['review_pending']==0 and seal['total']==42915
    blind={r['id']:r for r in read(root/'blind/all.jsonl')}
    new={r['id']:r for r in read(root/'sealed/new_decisions.jsonl')}
    for k,row in blind.items():validate_script(row,new[k])
    decisions={}
    for r in read(root/'private/e_reused_decisions.jsonl'):decisions[(r['canonical_index'],r['cell_key'])]=r['decision']
    for r in read(root/'private/join.jsonl'):decisions[(r['canonical_index'],r['cell_key'])]=new[r['id']]
    assert len(decisions)==40415
    raw=read(root/'private/compact_raw.jsonl');assert len(raw)==42915
    inputs=load_inputs(INPUT)
    dump(root/'gold_access_started.json',dict(utc=stamp(),seal_utc=seal['utc'],new_decisions_immutable=True,scope='full original three benchmarks; v2 main, v1 sensitivity'))
    gold={r['identity']:r for b in BENCHMARKS for r in read(INPUT.parent/'scoring'/(b+'_gold.jsonl'))}
    old={(r['canonical_index'],r['cell_key']):r for r in read(E/'per_question_scores_v2.jsonl')}
    assert len(old)==16123
    result=[];reused_checks=0
    for r in raw:
        key=(r['canonical_index'],r['cell_key']);row=inputs[key[0]];target=gold[r['identity']]['target']
        if r['benchmark']=='math500':
            prior=old[key]
            assert r['extraction']==prior['v1_extraction'] and prior['source_target']==target
            v1_correct=prior['v1_correct'];v2_correct=prior['correct']
            assert v1_correct==v2_correct
            ext=prior['extraction'];verification=prior['verification_status'];d=None
        else:
            d=decisions[key]
            ext=dict(extraction_status='ok' if d['selected_value'] is not None else d['type'],kind=d['selected_kind'],value=d['selected_value'])
            v2=native_score(ext,target,row);v1=native_score(r['extraction'],target,row)
            v1_correct=v1['correct'];v2_correct=v2['correct'];verification=v2['verification_status']
            if key in old:
                prior=old[key]
                assert v1_correct==prior['v1_correct'] and v2_correct==prior['correct'] and ext==prior['extraction']
        if key in old:reused_checks+=1
        result.append(dict(identity=r['identity'],canonical_index=key[0],cell_key=key[1],benchmark=r['benchmark'],task=r['task'],correct=v2_correct,v1_correct=v1_correct,extraction=ext,v1_extraction=r['extraction'],verification_status=verification,end_reason=r.get('end_reason'),generated_token_count=r.get('generated_token_count'),review_method=d['method'] if d else 'MATH_UNCHANGED_REUSE',anonymous_id=d['id'] if d else None))
    assert reused_checks==16123 and len({(r['identity'],r['cell_key']) for r in result})==42915
    write(root/'per_question_scores.jsonl',result)
    dump(root/'scoring_complete.json',dict(utc=stamp(),n=len(result),e_result_reproduced=16123,new=26792,math_unchanged=2500,gold_after_seal=True,scorer_core_unchanged=True,types=dict(Counter(r['extraction']['extraction_status'] for r in result))))
    print((root/'scoring_complete.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['seal','score']);p.add_argument('--root',required=True,type=Path);a=p.parse_args();{'seal':seal,'score':scoring}[a.command](a.root)
