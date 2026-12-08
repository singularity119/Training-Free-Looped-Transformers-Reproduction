# -*- coding: utf-8 -*-
import ast,json,re,sys,unicodedata,string,csv
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];S=H/'source/lm_eval';O=R.parent/'资产/报告/phase13/gpqa_lmeval0411_20261103_common426'
def load_nodes(path,names,env):
 tree=ast.parse(path.read_text());nodes=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names]
 assert {x.name for x in nodes}==set(names)
 for x in nodes:x.decorator_list=[]
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
 return env
env={'re':re,'sys':sys,'unicodedata':unicodedata,'Filter':object}
load_nodes(S/'filters/extraction.py',['RegexFilter','MultiChoiceRegexFilter'],env)
load_nodes(S/'filters/selection.py',['TakeFirstFilter'],env)
load_nodes(S/'tasks/gpqa/cot_zeroshot/utils.py',['preprocess'],env)
preprocess=env['preprocess']
# Scalar port of exact_match_hf_evaluate for ignore_case=True,ignore_punctuation=True.
# ASCII string.punctuation only; deliberately no whitespace stripping or number removal.
def normalize(x):return x.lower().translate(str.maketrans('','',string.punctuation))
def exact(pred,gold):return normalize(pred)==normalize(gold)
def filters(texts,docs):
 strict=env['RegexFilter'](regex_pattern=r'(?<=The answer is )(.*)(?=.)')
 flexible=env['MultiChoiceRegexFilter'](regex_pattern=r'(\([A-Z]\))',group_select=-1,ignore_case=True,ignore_punctuation=True)
 first=env['TakeFirstFilter']()
 return {n:list(first.apply(f.apply([[t] for t in texts],docs),docs)) for n,f in [('strict-match',strict),('flexible-extract',flexible)]}
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 cases=['The answer is (B).','Final answer: B','(A) initially; Final answer: B','The answer is (A).\nThe answer is (B).','beta','There is no selection.']
 syn=filters(cases,[{'choices':['alpha','beta','gamma','delta']}]*len(cases))
 assert syn['strict-match']==['(B)','[invalid]','[invalid]','(A)','[invalid]','[invalid]'],syn
 assert syn['flexible-extract']==['(B)','(B)','(A)','(B)','(B)','[invalid]'],syn
 assert exact('(B)','B') and not exact(' B ','B') and not exact('B explanation','(B)')
 dump(H/'synthetic.json',{'texts':cases,'outputs':syn,'metric_checks':'ASCII punctuation/case ignored, whitespace retained'})
 rows=json.loads((R/'.planning/phase13/gpqa_common_score/20261103_common_snapshot/scored_rows.json').read_text());assert len(rows)==2556
 pool={x['identity']:x for x in json.loads((R.parent/'资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json').read_text())['rows']}
 from tflt.loopscope.phase11_s2 import extract_s2
 texts=[];docs=[];prep=[]
 for r in rows:
  raw=json.loads(Path(r['raw_record']).read_text());assert raw['identity']==r['identity'] and raw['cell_key']==r['cell_key'];texts.append(raw['raw_completion']);choices=pool[r['identity']]['choices'];clean=[preprocess(x) for x in choices];docs.append({'choices':clean})
  prep.append({'identity':r['identity'],'cell_key':r['cell_key'],'choices_original':choices,'choices_preprocessed':clean,'changed':choices!=clean,'duplicate_after_preprocess':len(set(clean))!=4})
 result=filters(texts,docs);scored=[]
 for i,r in enumerate(rows):
  s2=extract_s2(texts[i]);rr={k:r[k] for k in ['identity','panel_index','cell_key','gold','prediction','correct','truncated','raw_record']};rr.update(S2_prediction=s2['predicted_label'],S2_correct=s2['predicted_label']==r['gold'],filters={})
  for name,out in result.items():rr['filters'][name]={'output':out[i],'normalized':normalize(out[i]),'correct':exact(out[i],'('+r['gold']+')'),'fallback_invalid':out[i]=='[invalid]','unusable_answer':normalize(out[i]) not in list('abcd')}
  scored.append(rr)
 # Isolate preprocessing effect without selecting a preferred score.
 raw_result=filters(texts,[{'choices':pool[r['identity']]['choices']} for r in rows])
 sensitivity=[{'identity':rows[i]['identity'],'cell_key':rows[i]['cell_key'],'official_preprocessed':result['flexible-extract'][i],'actual_display_choices':raw_result['flexible-extract'][i]} for i in range(len(rows)) if result['flexible-extract'][i]!=raw_result['flexible-extract'][i]]
 table=[];pairs=[]
 for name in result:
  for arm in ['Native','LoopK2','C2','A','B','B-MN']:
   rr=[r for r in scored if r['cell_key']==arm];n=len(rr);assert n==426;count=sum(r['filters'][name]['correct'] for r in rr);fail=sum(r['filters'][name]['unusable_answer'] for r in rr)
   table.append({'filter':name,'arm':arm,'N':n,'C':count,'ACC':100*count/n,'unusable_answer':fail,'unusable_rate':100*fail/n,'fallback_invalid':sum(r['filters'][name]['fallback_invalid'] for r in rr),'S2_C':sum(r['S2_correct'] for r in rr),'final_C':sum(r['correct'] for r in rr),'delta_S2_pp':100*(count-sum(r['S2_correct'] for r in rr))/n,'delta_final_pp':100*(count-sum(r['correct'] for r in rr))/n})
  k={r['identity']:r['filters'][name]['correct'] for r in scored if r['cell_key']=='LoopK2'};c={r['identity']:r['filters'][name]['correct'] for r in scored if r['cell_key']=='C2'}
  gain=sum(c[i] and not k[i] for i in c);loss=sum(k[i] and not c[i] for i in c);pairs.append({'filter':name,'N':426,'C2_only_correct':gain,'Loop_only_correct':loss,'both_correct':sum(c[i] and k[i] for i in c),'both_wrong':sum(not c[i] and not k[i] for i in c),'delta_pp':100*(gain-loss)/426})
 O.mkdir(parents=True,exist_ok=True)
 dump(H/'scored_rows.json',scored);dump(H/'summary.json',table);dump(H/'paired.json',pairs);dump(H/'preprocess_changes.json',[x for x in prep if x['changed']]);dump(H/'preprocess_sensitivity.json',sensitivity)
 with (O/'accuracy.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 dump(H/'verification.json',{'N':426,'pairs':2556,'filters':['strict-match','flexible-extract'],'official_classes_executed_via_AST':True,'registration_decorators_removed_only':True,'metric_scalar_port':True,'synthetic_cases':6,'changed_option_identities':len({x['identity'] for x in prep if x['changed']}),'post_preprocess_duplicate_identities':len({x['identity'] for x in prep if x['duplicate_after_preprocess']}),'preprocess_output_differences':len(sensitivity),'gold_mapping':'existing exact letters, actual presented order retained, no reshuffle','generation_rerun':False})
 print(json.dumps({'table':table,'paired':pairs,'preprocess_differences':len(sensitivity)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
