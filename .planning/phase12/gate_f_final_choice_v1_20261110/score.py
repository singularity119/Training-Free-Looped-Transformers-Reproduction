"""Score sealed v1 decisions and preserve per-row frozen old outcomes."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path

from tflt.loopscope.phase12_followup_scoring import score_one
from tflt.loopscope.phase12_followup_scoring_lcb import RULE_VERSION as LCB_RULE


CODE = ('autologi','livecodebench')
PURE = ('aime2025','zebralogic','supergpqa')


def read_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def key(row):
    return row['identity'],row['cell_key'],row['rollout_id']


def unique(rows, get_key):
    result = {}
    for row in rows:
        index = get_key(row)
        if index in result:
            raise ValueError('duplicate identity '+str(index))
        result[index] = row
    return result


def old_value(benchmark, old):
    if benchmark=='supergpqa':
        old=old['primary']
    if benchmark=='livecodebench':
        return old['code'] if old['status']=='ok' else None
    return old['value'] if old['extraction_status']=='ok' else None


def new_decision(benchmark, value):
    decision = {'extraction_status':'ok','value':value}
    if benchmark=='autologi':
        decision['kind']='python_literal'
    if benchmark=='livecodebench':
        decision.update(status='ok',code=value,rule_version=LCB_RULE)
    if benchmark=='supergpqa':
        return {'primary':decision,'author_control':decision,'divergence_reason':None}
    return decision


def decide(row, prev, public, target, sandbox, equivalent_views=()):
    benchmark=row['benchmark']
    previous=old_value(benchmark,prev['extraction'])
    old=prev['score']
    old_state='I' if old['correct'] is None else 'C' if old['correct'] else 'W'
    assert old['correct'] is None or type(old['correct']) is bool
    cache=[]

    def view(value,name):
        if old_state=='I':
            return {'state':'I','score_source':'retained_old_I','score_status':old['score_status']}
        if value is None:
            return {'state':'U','score_source':'unresolved_extraction','score_status':'unresolved'}
        if value==previous or name in equivalent_views:
            return {'state':old_state,'score_source':'reused_old_score','score_status':old['score_status']}
        for prior_value,result in cache:
            if prior_value==value:
                return result
        if benchmark in CODE and sandbox is None:
            raise RuntimeError('changed code requires admitted namespace backend')
        score=score_one(public,new_decision(benchmark,value),target,sandbox)
        correct=score['correct']
        assert correct is None or type(correct) is bool
        result={'state':'I' if correct is None else 'C' if correct else 'W',
                'score_source':'frozen_native_rescore','score_status':score['score_status']}
        cache.append((value,result))
        return result

    automatic=view(row['automatic'],'automatic')
    final=view(row['prediction'],'final')
    return {'identity':row['identity'],'cell_key':row['cell_key'],'rollout_id':row['rollout_id'],
            'benchmark':benchmark,'review_id':row['review_id'],'old_state':old_state,
            'old_parsed':previous is not None,'old_score_status':old['score_status'],
            'automatic_parsed':row['automatic'] is not None,'parsed':row['prediction'] is not None,
            'automatic':automatic,'final':final,'changed_from_old':previous!=row['prediction'],
            'changed_by_review':row['automatic']!=row['prediction'], 'rescored_distinct_payloads':len(cache)}


def score_view(pred_path, old_path, inference, scoring, out, mode, sandbox=None, equivalence=None):
    benches=CODE if mode=='code' else PURE
    rows=[r for r in read_rows(pred_path) if r['benchmark'] in benches]
    predictions=unique(rows,key)
    expected=5835 if mode=='code' else 11200
    assert len(predictions)==expected
    previous=unique(read_rows(old_path),key)
    assert set(previous)==set(predictions)
    assert all(r['extraction_was_blind'] is True and r['target_gold_loaded'] is True for r in previous.values())
    equivalence={} if equivalence is None else equivalence
    assert set(equivalence)<=set(predictions)
    wanted={row['identity'] for row in rows}
    inputs={}
    targets={}
    for benchmark in benches:
        needed={r['identity'] for r in rows if r['benchmark']==benchmark}
        if mode=='pure':
            inputs.update(unique((r for r in read_rows(inference/f'{benchmark}.jsonl') if r['identity'] in needed),lambda r:r['identity']))
        else:
            inputs.update({identity:{'identity':identity,'benchmark':benchmark} for identity in needed})
        changed={r['identity'] for r in rows if r['benchmark']==benchmark
                 and previous[key(r)]['score']['correct'] is not None
                 and any(r[field] is not None and r[field]!=old_value(benchmark,previous[key(r)]['extraction'])
                         and view not in equivalence.get(key(r),())
                         for field,view in (('prediction','final'),('automatic','automatic')))}
        if changed:
            targets.update(unique((r for r in read_rows(scoring/f'{benchmark}_scoring.jsonl') if r['identity'] in changed),lambda r:r['identity']))
            assert changed<=set(targets)
    assert set(inputs)==wanted

    def evaluate(row):
        identity=row['identity']
        return decide(row,previous[key(row)],inputs[identity],targets.get(identity),sandbox,equivalence.get(key(row),()))

    out.mkdir(exist_ok=False)
    counts=defaultdict(Counter)
    with (out/'results.jsonl').open('x') as detail, (out/'changes.jsonl').open('x') as changes:
        pool=ThreadPoolExecutor(max_workers=4 if mode=='code' else 1)
        try:
            for result in pool.map(evaluate,rows):
                detail.write(json.dumps(result,ensure_ascii=False)+'\n')
                counter=counts[result['benchmark'],result['cell_key']]
                counter['N']+=1
                for view,state,parsed in (
                    ('old',result['old_state'],result['old_parsed']),
                    ('automatic',result['automatic']['state'],result['automatic_parsed']),
                    ('final',result['final']['state'],result['parsed'])):
                    counter[f'{view}_{state}']+=1
                    counter[f'{view}_parsed']+=parsed
                    if view!='old':
                        counter[f'{view}_{result[view]["score_source"]}']+=1
                counter['rescored_distinct_payloads']+=result['rescored_distinct_payloads']
                counter['changed_from_old']+=result['changed_from_old']
                counter['changed_by_review']+=result['changed_by_review']
                if result['changed_from_old'] or result['changed_by_review'] or result['old_state']!=result['final']['state'] or result['final']['state']=='I':
                    changes.write(json.dumps(result,ensure_ascii=False)+'\n')
        finally:
            pool.shutdown(wait=True)
    summary={'mode':mode,'N':expected,'groups':[{'benchmark':b,'cell_key':c,**count} for (b,c),count in sorted(counts.items())]}
    with (out/'summary.json').open('x') as stream:
        json.dump(summary,stream,ensure_ascii=False,indent=2)
    print(json.dumps({'mode':mode,'N':expected,'rescored_distinct_payloads':sum(c['rescored_distinct_payloads'] for c in counts.values())}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','old','inference','scoring','out','work','python-autologi','python-lcb','literal-equivalence'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--mode',choices=('code','pure'),required=True)
    args=parser.parse_args()
    sandbox=None
    equivalence=None
    if args.literal_equivalence:
        manifest=json.loads(args.literal_equivalence.read_text())
        assert manifest['uses_new_scores'] is False
        equivalence={k:r['views'] for k,r in unique(manifest['rows'],key).items()}
    if args.mode=='code':
        from tflt.loopscope import phase12_followup_scoring_namespace as namespace
        from probe_readback import install
        install(namespace)
        sandbox=namespace.NamespaceSandbox(args.scoring,python_autologi=args.python_autologi,python_lcb=args.python_lcb,
                                           work_root=args.work/'sandboxes')
        probe=sandbox.probe()
        with (args.work/'isolation_probe.json').open('x') as stream:
            json.dump(probe,stream,indent=2)
        if probe.get('isolation_verified') is not True:
            raise RuntimeError('deployment_isolation_probe_failed')
    score_view(args.predictions,args.old,args.inference,args.scoring,args.out,args.mode,sandbox,equivalence)


if __name__=='__main__':
    main()
