import json
from pathlib import Path
from collections import Counter
from tflt.loopscope.phase11_s2 import extract_s2
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';D=A/'报告/phase11/gate-d13-gpqa-output-review-20261022T110000';C=R/'.planning/phase13/gpqa_common_score/20261103_common_snapshot'
def read(p):return json.loads(p.read_text())
def jl(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def stats(rr,pkey,ckey):
 n=len(rr);c=sum(x[ckey] for x in rr);u=sum(x[pkey] is None for x in rr);return {'N':n,'C':c,'W':n-c-u,'U':u,'ACC':100*c/n}
def main():
 current=[x for x in read(C/'scored_rows.json') if x['cell_key'] in ['LoopK2','C2']];ids={x['identity'] for x in current};assert len(ids)==426
 rows=[]
 for x in current:
  raw=read(Path(x['raw_record']));s2=extract_s2(raw['raw_completion']);assert s2['predicted_label']==raw['extraction']['predicted_label']
  rows.append({**x,'s2_prediction':s2['predicted_label'],'s2_correct':s2['predicted_label']==x['gold'],'s2_mode':s2['answer_mode']})
 tables=[]
 for arm in ['LoopK2','C2']:
  rr=[x for x in rows if x['cell_key']==arm];change=Counter(('C' if x['s2_correct'] else 'U' if x['s2_prediction'] is None else 'W',x['outcome']) for x in rr)
  tables.append({'arm':arm,'S2':stats(rr,'s2_prediction','s2_correct'),'final':stats(rr,'prediction','correct'),'truncated':sum(x['truncated'] for x in rr),'s2_modes':dict(Counter(x['s2_mode'] for x in rr)),'S2_to_final_matrix':{s:{t:change[s,t] for t in 'CWU'} for s in 'CWU'},'correct_recovered':sum(not x['s2_correct'] and x['correct'] for x in rr),'correct_lost':sum(x['s2_correct'] and not x['correct'] for x in rr),'by_end':{str(tr):{'N':len(z:=[x for x in rr if x['truncated']==tr]),'S2_C':sum(x['s2_correct'] for x in z),'final_C':sum(x['correct'] for x in z),'S2_U':sum(x['s2_prediction'] is None for x in z),'final_U':sum(x['prediction'] is None for x in z)} for tr in [False,True]}})
 paired=[];lookup={(x['identity'],x['cell_key']):x for x in rows}
 for key in ['s2_correct','correct']:
  gain=sum(lookup[i,'C2'][key] and not lookup[i,'LoopK2'][key] for i in ids);loss=sum(lookup[i,'LoopK2'][key] and not lookup[i,'C2'][key] for i in ids)
  paired.append({'rule':key,'C2_only_correct':gain,'Loop_only_correct':loss,'net':gain-loss,'delta_pp':100*(gain-loss)/426})
 # Historical existing predictions are read as a separate version; no semantic re-review.
 historical=[x for x in jl(D/'scoring/scored-rows.jsonl') if x['source']=='D11'];assert len(historical)==1344
 hist_tables=[]
 for cell in ['native','current_t_k2_l05','fixed_t0_k3_l09']:
  for scope in ['full448','common426']:
   rr=[x for x in historical if x['cell']==cell and (scope=='full448' or x['identity'] in ids)]
   hist_tables.append({'cell':cell,'scope':scope,'S2':stats(rr,'s2_label','old_correct'),'D13_final':stats(rr,'selected_label','new_correct')})
 compare=[]
 for x in historical:
  if x['cell']!='current_t_k2_l05' or x['identity'] not in ids:continue
  now=lookup[x['identity'],'C2'];raw=read(Path(now['raw_record']));old=read(Path(x['path']))['record'];oldtext=old['final_span']['final_text']
  s2=extract_s2(oldtext);assert s2['predicted_label']==x['s2_label']
  compare.append({'identity':x['identity'],'panel_index':now['panel_index'],'text_equal':oldtext==raw['raw_completion'],'tokens_equal':old['generated_token_ids']==raw['generated_token_ids'],'s2_equal':s2['predicted_label']==now['s2_prediction'],'old_s2':s2['predicted_label'],'current_s2':now['s2_prediction'],'old_final':x['selected_label'],'current_final':now['prediction'],'final_equal':x['selected_label']==now['prediction'],'old_correct':x['new_correct'],'current_correct':now['correct'],'old_raw':x['path'],'current_raw':now['raw_record']})
 assert len(compare)==426
 comp_summary={k:sum(x[k] for x in compare) for k in ['text_equal','tokens_equal','s2_equal','final_equal']}
 save('current_rows.json',rows);save('current_tables.json',tables);save('paired.json',paired);save('D11_tables.json',hist_tables);save('D11_same426.json',compare);save('D11_differences.json',[x for x in compare if not all(x[k] for k in ['text_equal','tokens_equal','s2_equal','final_equal'])]);save('summary.json',{'current_tables':tables,'paired':paired,'historical_D11':hist_tables,'D11_same426':comp_summary})
 print(json.dumps({'current_tables':tables,'paired':paired,'historical_D11':hist_tables,'D11_same426':comp_summary},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
