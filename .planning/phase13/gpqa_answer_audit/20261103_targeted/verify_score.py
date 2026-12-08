import json,random,importlib.util
from pathlib import Path
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';OUT=A/'报告/phase13/gpqa_answer_audit_20261103_targeted';OUT.mkdir(exist_ok=True)
def jl(p):return [json.loads(l) for l in Path(p).read_text().split('\n') if l.strip()]
def save(n,v):(OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
pred=json.loads((H/'predictions_before_join.json').read_text());join=json.loads((H/'private_join.json').read_text());blind=json.loads((H/'blind.json').read_text())
old=json.loads((A/'报告/phase13/rescore_20261103_final_choice/per_item.json').read_text())
lookup={(r['identity'],r['arm']):r for r in old}
root=A/'报告/phase11/gate-d13-gpqa-output-review-20261022T110000'
golds=jl(root/'sealed/D11-gold.jsonl');pool=json.loads((A/'数据/phase13/gate_c/restored_20261102/instruct-pool.json').read_text())['rows'];hist_join=jl(root/'sealed/join-map.jsonl');hist_blind={r['id']:r for r in jl(root/'blind/all.jsonl')};history=jl(root/'scoring/scored-rows.jsonl')
pg={p['identity']:p for p in pool};gg={g['identity']:g for g in golds};hj={r['identity']:hist_blind[r['id']] for r in hist_join if r['source']=='D11'}
rng=random.Random(20261008)
assert len(pool)==len(golds)==448
for i,(p,g) in enumerate(zip(pool,golds)):
 order=list(range(4));rng.shuffle(order)
 assert p['source_index']==i and p['identity']==g['identity']
 assert g['option_source_indices']==order and g['gold_letter']=='ABCD'[order.index(0)]
 assert p['choices']==[hj[p['identity']]['options'][k] for k in 'ABCD']
corrections=[];audit=[]
for d,j,b in zip(pred,join,blind):
 assert d['id']==j['id']==b['id'];p=pg[j['identity']];g=gg[j['identity']]
 raw=json.loads(Path(j['raw_record']).read_text())
 assert raw['identity']==j['identity'] and raw['cell_key']==j['arm']
 assert raw['input_token_ids']==p['input_ids']
 assert [o['text'] for o in b['options']]==p['choices']
 assert j['gold']==g['gold_letter']
 correct=d['prediction']==g['gold_letter'] if d['prediction'] else False
 r={**j,'audit_prediction':d['prediction'],'audit_correct':correct,'audit_evidence':d}
 if d['prediction']!=j['prediction']:
  corrections.append(r)
  dst=lookup[j['identity'],j['arm']];dst.update(prediction=d['prediction'],correct=correct,source='manual_gpqa_exact_terminal_text',unresolved_reason=None)
 audit.append(r)
assert len(audit)==256 and len(corrections)==1
save('per_item_audit.json',audit);save('corrections.json',corrections)
summary=[]
for arm in ['C2','LoopK2']:
 rr=[r for r in audit if r['arm']==arm];c=sum(r['audit_correct'] for r in rr);u=sum(r['audit_prediction'] is None for r in rr)
 summary.append({'arm':arm,'N':128,'C':c,'U':u,'ACC':100*c/128,'old_C':sum(r['correct'] for r in rr),'bounds':[100*c/128,100*(c+u)/128]})
ids=[r['identity'] for r in audit if r['arm']=='C2'];pairs=([lookup[i,'C2']['correct'] for i in ids],[lookup[i,'LoopK2']['correct'] for i in ids])
from tflt.loopscope.phase13_scoring import compare
paired=compare([pairs],method='mcnemar')
spec=importlib.util.spec_from_file_location('base',R/'.planning/phase13/rescore/20261103_existing/rescore.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
panel=jl(R/'.planning/phase13/gate_a/panel.jsonl');cs,_,_=b.contrasts(old,panel,'combined');save('comparisons_15_corrected.json',cs)
oldcs=json.loads((A/'报告/phase13/rescore_20261103_final_choice/comparisons_combined.json').read_text());changes=[{'benchmark':x['benchmark'],'treatment':x['treatment'],'reference':x['reference'],'old_delta':y['delta_pp'],'new_delta':x['delta_pp'],'old_holm':y['p_holm_15'],'new_holm':x['p_holm_15']} for x,y in zip(cs,oldcs) if x['delta_pp']!=y['delta_pp'] or x['p_holm_15']!=y['p_holm_15']]
same=[]
for source in ['D9','D11','D12']:
 for cell in ['native','current_t_k2_l05','fixed_t0_k3_l09']:
  rr=[r for r in history if r['source']==source and r['cell']==cell and r['identity'] in ids];assert len(rr)==128
  same.append({'source':source,'cell':cell,'N':128,'strict_C':sum(r['old_correct'] for r in rr),'final_choice_C':sum(r['new_correct'] for r in rr)})
result={'mapping_check':{'full448_seed_permutation':True,'gold_replay_against_historical_D11':True,'choices_match_D11':True,'raw_input_ids_match_pool_256':True,'source_csv_independently_reread_this_turn':False},'review_scope':{'total':256,'priority':71,'terminal_script':248,'manual_terminal':7,'manual_full_output_exact_mapping':1,'gold_arm_hidden_in_review_view':True,'historical_gold_seen':True},'summary':summary,'C2_minus_LoopK2_exploratory':paired,'changed_original_15':changes,'holm_significant_corrected':sum(r['reject_holm_05'] for r in cs),'historical_same128':same,'corrections':1}
save('verification.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
