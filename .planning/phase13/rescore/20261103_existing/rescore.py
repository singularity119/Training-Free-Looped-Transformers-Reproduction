"""Rescore existing Phase 13 predictions, preserving frozen provenance tiers."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from tflt.loopscope.phase13_scoring import compare, holm_adjust, BBH_TASKS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ASSET=ROOT.parent/'资产'
OUT=ASSET/'报告/phase13/rescore_20261103_existing'
DIAG=ROOT/'.planning/phase13/format_diagnosis/20261103_followup'
OLD=ASSET/'报告/phase13/gate_d_20261103T0215'
ARMS=['Native','LoopK2','C2','A','B','B-MN']
BENCHMARKS=[('GPQA',['gpqa_main']),('LogiQA',['logiqa2']),('BBH',list(BBH_TASKS))]


def readjl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def dump(name, data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def csvdump(name, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def predictions():
    sealed=readjl(ROOT/'.planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl')
    scan={(r['identity'],r['cell_key']):r for r in json.loads((DIAG/'scan.json').read_text())}
    manual={(r['identity'],r['cell_key']):r for r in json.loads((DIAG/'manual_eos_review.json').read_text())['records']
            if r['stratum']=='date_understanding' and r['review_status']=='explicit_nonstandard_final'}
    assert len(manual)==15
    prior_class={(r['identity'],r['cell_key']):r for r in json.loads((ASSET/'报告/phase13/format_diagnosis_20261103_followup/classification.json').read_text())}
    panel=readjl(ROOT/'.planning/phase13/gate_a/panel.jsonl')
    assert len(sealed)==3840 and {(r['identity'],r['cell_key']) for r in sealed}=={(p['identity'],a) for p in panel for a in ARMS}
    result=[]
    for s in sealed:
        key=s['identity'],s['cell_key'];d=scan[key];e=s['extraction'];value=None;source='unresolved'
        reason=prior_class[key]['diagnostic_category'] if key in prior_class else None
        if e['extraction_status'] in ['ok','unique_valid']:
            if e.get('kind')=='text':
                assert not s['truncated'] and len(d['candidate_values'])==1 and d['unknown_payload_count']==0
                value=d['candidate_values'][0];source='automatic_text_option_mapping'
            else:
                assert e.get('kind') in [None,'option','literal']
                value=e.get('predicted_label',e.get('value'));source='original_canonical'
        elif d['category'] in ['clear_format_variant','same_answer_format_disagreement'] and not d['truncated']:
            value=d['recoverable_value'];source='automatic_completed_recovery'
        elif key in manual:
            value=manual[key]['explicit_terminal_label'];source='manual_15_date_final'
        if value is not None:
            allowed=['True','False'] if s['stratum']=='boolean_expressions' else ['A','B','C','D'] if s['stratum'] in ['gpqa_main','logiqa2'] else [o['label'] for o in d['options']]
            assert value in allowed
            reason=None
        else:
            assert reason in ['truncated_with_candidate','truncated_without_supported_final','no_completed_final','genuine_conflict','unresolved']
        result.append({'identity':s['identity'],'panel_index':s['panel_index'],'stratum':s['stratum'],'arm':s['cell_key'],
                       'prediction':value,'source':source,'unresolved_reason':reason,'truncated':s['truncated'],
                       'original_extraction_status':e['extraction_status'],'raw_record':s['raw_record']})
    assert Counter(r['source'] for r in result)=={'original_canonical':1605,'automatic_text_option_mapping':9,
                'automatic_completed_recovery':2145,'manual_15_date_final':15,'unresolved':66}
    assert sum(r['truncated'] for r in result if r['source']=='original_canonical')==13
    return result,panel


def metrics(rows):
    n=len(rows);c=sum(r['correct'] for r in rows);u=sum(r['prediction'] is None for r in rows)
    ac=sum(r['auto_correct'] for r in rows);au=sum(r['auto_prediction'] is None for r in rows)
    sc=sum(r['strict_correct'] for r in rows)
    return {'N':n,'C':c,'W':n-c-u,'parsed':n-u,'U':u,'acc_pct':100*c/n,
        'bounds_pct':[100*c/n,100*(c+u)/n],'strict_C':sc,'strict_acc_pct':100*sc/n,
        'delta_strict_pp':100*(c-sc)/n,'auto_C':ac,'auto_U':au,'auto_acc_pct':100*ac/n,
        'auto_bounds_pct':[100*ac/n,100*(ac+au)/n],
        'manual_N':sum(r['source']=='manual_15_date_final' for r in rows),
        'manual_correct':sum(r['correct'] for r in rows if r['source']=='manual_15_date_final'),
        'source_counts':dict(Counter(r['source'] for r in rows)),
        'unresolved_reasons':dict(Counter(r['unresolved_reason'] for r in rows if r['prediction'] is None))}


def contrasts(rows,panel,view):
    by={(r['identity'],r['arm']):r for r in rows}
    ck,pk=('correct','prediction') if view=='combined' else ('auto_correct','auto_prediction')
    results=[];transitions=[];descriptive=[]
    for benchmark,strata in BENCHMARKS:
        for tr,ref in [('A','LoopK2'),('A','C2'),('B','LoopK2'),('B','C2'),('B','B-MN'),('LoopK2','Native')]:
            pairs=[];bounds=[];ut=ur=0
            for st in strata:
                ids=[p['identity'] for p in panel if p['stratum']==st]
                a=[by[i,tr][ck] for i in ids];b=[by[i,ref][ck] for i in ids]
                at=sum(by[i,tr][pk] is None for i in ids);bt=sum(by[i,ref][pk] is None for i in ids)
                ut+=at;ur+=bt;pairs.append((a,b))
                bounds.append([100*(sum(a)-sum(b)-bt)/len(ids),100*(sum(a)+at-sum(b))/len(ids)])
                for i,x,y in zip(ids,a,b):
                    transitions.append({'view':view,'benchmark':benchmark,'stratum':st,'identity':i,'treatment':tr,'reference':ref,
                        'transition':('R' if y else 'W')+'->'+('R' if x else 'W'),
                        'treatment_unresolved':by[i,tr][pk] is None,'reference_unresolved':by[i,ref][pk] is None})
            base={'view':view,'benchmark':benchmark,'treatment':tr,'reference':ref,
                'treatment_U':ut,'reference_U':ur,
                'unresolved_delta_bounds_pp':[sum(v[k] for v in bounds)/len(bounds) for k in [0,1]]}
            if tr=='LoopK2':
                descriptive.append({**base,'delta_pp':sum(100*(sum(a)-sum(b))/len(a) for a,b in pairs)/len(pairs)})
            else:
                r=compare(pairs,method='bbh_permutation' if benchmark=='BBH' else 'mcnemar')
                assert abs(r['delta_pp']-100*(r['wrong_to_right']-r['right_to_wrong'])/r['n'])<1e-10
                results.append({**base,**r})
    assert len(results)==15
    for r,adj in zip(results,holm_adjust([r['p_raw'] for r in results])):
        r.update(p_holm_15=adj,reject_holm_05=adj<=.05)
    return results,transitions,descriptive


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    rows,panel=predictions()
    dump('predictions_before_gold.json',rows)
    dump('provenance.json',{'scope':'POST_HOC_SENSITIVITY_ORIGINAL_640x6','rules':str(HERE/'RULES.md'),
        'gold_access_utc':datetime.now(timezone.utc).isoformat(),'gold_source':str(OLD/'gold_mapping.json'),
        'original_prediction_source':str(ROOT/'.planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl'),
        'diagnostic_source':str(DIAG/'scan.json'),'manual_source':str(DIAG/'manual_eos_review.json'),
        'historically_gold_blind':False,'new_inference':False,'original_canonical_truncated_retained':13})
    gold={r['identity']:r['target'].strip('()') for r in json.loads((OLD/'gold_mapping.json').read_text())['mapping']}
    strict={(r['identity'],r['arm']):r for r in json.loads((OLD/'per_item.json').read_text())}
    for r in rows:
        r['gold']=gold[r['identity']]
        r['correct']=r['prediction'] is not None and r['prediction']==r['gold']
        r['auto_prediction']=None if r['source']=='manual_15_date_final' else r['prediction']
        r['auto_correct']=r['auto_prediction'] is not None and r['auto_prediction']==r['gold']
        r['strict_correct']=strict[r['identity'],r['arm']]['correct']
        if r['source']=='original_canonical':
            assert r['correct']==r['strict_correct']
    tables=[]
    for b,st in BENCHMARKS+[(t,[t]) for t in BBH_TASKS]:
        for arm in ARMS:
            subset=[r for r in rows if r['arm']==arm and r['stratum'] in st]
            m=metrics(subset)
            if b=='BBH':
                m['macro_acc_pct']=sum(metrics([r for r in subset if r['stratum']==t])['acc_pct'] for t in BBH_TASKS)/4
                m['micro_acc_pct']=m['acc_pct'];assert m['macro_acc_pct']==m['micro_acc_pct']
            tables.append({'benchmark':b,'arm':arm,**m})
    dump('per_item.json',rows);csvdump('per_item.csv',rows)
    dump('summary.json',tables);csvdump('summary.csv',tables)
    for view in ['combined','automatic_only']:
        cs,ts,ds=contrasts(rows,panel,view)
        dump(f'comparisons_{view}.json',cs);csvdump(f'comparisons_{view}.csv',cs)
        csvdump(f'transitions_{view}.csv',ts);dump(f'loop_native_{view}.json',ds)
    print(json.dumps({'source_counts':dict(Counter(r['source'] for r in rows)),
        'main_summary':[r for r in tables if r['benchmark'] in ['GPQA','LogiQA','BBH']]},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
