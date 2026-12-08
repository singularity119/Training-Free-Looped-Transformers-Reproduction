import json,csv,collections
from pathlib import Path
from datetime import datetime,timezone
H=Path(__file__).resolve().parent;R=H.parents[3];O=R/'资产/报告/phase13/logiqa_bbh_unified_20261110';O.mkdir(parents=True,exist_ok=True)
now=lambda:datetime.now(timezone.utc).isoformat()
p=json.loads((H/'private.json').read_text());dec={x['id']:x for x in json.loads((H/'automatic.json').read_text())};review=[]
for i in range(3):
 for pref,inp in [('review','blind'),('supplement_review','supplement')]:
  src={x['id']:x for x in map(json.loads,(H/f'{inp}_{i}.jsonl').open())};rr=[json.loads(l) for l in (H/f'{pref}_{i}.jsonl').open()];assert {x['id'] for x in rr}==set(src)
  for x in rr:
   assert x['prediction'] is None or x['prediction'] in src[x['id']]['answer_domain'];assert x['evidence'] in src[x['id']]['text'];x['method']='anonymous_semantic_review';dec[x['id']]=x;review.append(x['id'])
assert len(dec)==3072 and len(set(review))==127
rows=[];same={}
for x in p:
 d=dec[x['id']];raw=json.loads(Path(x['raw_record']).read_text());key=(tuple((v['label'],v['text']) for v in x['options']),raw['raw_completion'])
 if key in same:assert same[key]==d['prediction'],x['id']
 same[key]=d['prediction'];rows.append({k:x[k] for k in ['id','identity','stratum','cell_key','raw_record','truncated']}|d)
with (O/'predictions_sealed.jsonl').open('w') as f:
 for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal={'sealed_at':now(),'rows':3072,'reviewed':127,'truncated':8,'duplicate_text_consistent':True,'gold_read_this_run':False};(H/'seal.json').write_text(json.dumps(seal,indent=2))
# Gold is loaded only after complete prediction sealing.
goldstart=now();gold=json.loads((R/'资产/报告/phase13/gate_d_20261103T0215/gold_mapping.json').read_text())['mapping'];gm={x['identity']:x['target'].strip('()') for x in gold}
old=json.loads((R/'资产/报告/phase13/rescore_20261103_final_choice/predictions_before_gold.json').read_text());print('old type',type(old).__name__)
if isinstance(old,dict):print(old.keys())
om={(x['identity'],x['arm']):x for x in old}
for x in rows:
 x['gold']=gm[x['identity']];x['outcome']='U' if x['prediction'] is None else ('C' if x['prediction']==x['gold'] else 'W');x['old_prediction']=om[x['identity'],x['cell_key']]['prediction']
 x['old_outcome']='U' if x['old_prediction'] is None else ('C' if x['old_prediction']==x['gold'] else 'W')
(H/'gold_join.json').write_text(json.dumps({'started_at':goldstart,'sealed_at':seal['sealed_at'],'matched':len({x['identity'] for x in rows})},indent=2))
arms=['Native','LoopK2','C2','A','B','B-MN'];tasks=['logical_deduction_five_objects','tracking_shuffled_objects_five_objects','boolean_expressions','date_understanding'];scopes={'LogiQA':['logiqa2'],'BBH_macro':tasks}|{t:[t] for t in tasks};table=[];pairs=[]
for scope,ts in scopes.items():
 subset=[x for x in rows if x['stratum'] in ts];by={(x['cell_key'],x['identity']):x for x in subset}
 for arm in arms:
  a=[x for x in subset if x['cell_key']==arm];c=collections.Counter(x['outcome'] for x in a);n=len(a);assert n==(256 if scope in ['LogiQA','BBH_macro'] else 64)
  v=dict(scope=scope,configuration=arm,N=n,C=c['C'],W=c['W'],U=c['U'],ACC_pct=100*c['C']/n,upper_pct=100*(c['C']+c['U'])/n,old_C=sum(x['old_outcome']=='C' for x in a))
  for ref in ['Native','LoopK2']:
   gain=sum(x['outcome']=='C' and by[ref,x['identity']]['outcome']!='C' for x in a);loss=sum(x['outcome']!='C' and by[ref,x['identity']]['outcome']=='C' for x in a)
   v['delta_'+ref+'_pp']=100*(gain-loss)/n;pairs.append(dict(scope=scope,target=arm,reference=ref,N=n,gain=gain,loss=loss,delta_pp=100*(gain-loss)/n))
  table.append(v)
def write(name,rr):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
write('summary.csv',table);write('paired.csv',pairs);write('per_question.csv',rows);changes=[x for x in rows if x['prediction']!=x['old_prediction']];(O/'changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2))
lines=['# LogiQA与BBH四任务统一最终选择v1','', '仅重评既有3072条，无新推理。全量重新筛查；59条初始复核（含全部8条截断）+68条自动接受补查，共127条匿名语义复核。不是逐字人工通读全部输出。预测先封存后关联gold；历史汇总已见。','', '规则沿GPQA Gate H r3：最后完整明确且未撤回的承诺；截断/EOS不单独决定；标签文本冲突或未完成再推理为U。主ACC=C/N，U保留分母，界限非置信区间。BBH四任务各64等权macro恰等于本面板micro。不新增显著性检验。','']
for scope in scopes:
 lines+=['## '+scope,'','|配置|C/N|U|ACC%|ΔNative pp|ΔLoopK2 pp|旧v1正确数|','|---|---:|---:|---:|---:|---:|---:|']
 for x in table:
  if x['scope']==scope:lines.append(f"|{x['configuration']}|{x['C']}/{x['N']}|{x['U']}|{x['ACC_pct']:.4f}|{x['delta_Native_pp']:+.4f}|{x['delta_LoopK2_pp']:+.4f}|{x['old_C']}|")
 lines+=['']
lines += [f'预测变化{len(changes)}条，逐题见changes.json；旧结果保留。', '', '来源：Phase13 Gate C原始输出；gold沿原Gate D按identity关联。复核材料仅匿名编号、实际选项、完整输出与截断标记。']
(O/'REPORT.md').write_text('\n'.join(lines));print(json.dumps({'rows':len(rows),'changes':len(changes),'U':sum(x['outcome']=='U' for x in rows),'summary':table[:12]},ensure_ascii=False,indent=2))
