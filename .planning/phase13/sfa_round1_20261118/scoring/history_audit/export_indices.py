"""Export historical comparison indices without copying gold."""
import csv,json
from pathlib import Path
R=Path('/Users/singularity/Desktop/tflt_digai');O=Path(__file__).resolve().parent
audit_path=O/'history_audit.json'
if audit_path.exists():
 A=json.loads(audit_path.read_text());assert A['status']=='PASS',A['issues']
else:
 A={'reference_mapping':dict.fromkeys(['Native','LoopK2','K2_fixed_t0_lambda0.1','K2_fixed_t0_lambda0.5','K2_fixed_t0_lambda0.9','K2_current_t_lambda0.1','C2','K2_current_t_lambda0.9']),'benchmarks':{}}
 for bench,path,parser,cap in [('gpqa','gpqa_B_final_20261116/final_per_question.csv','exact_final_line_v1',8192),('mmlupro','mmlupro_B_2048_all18_20261116/per_question.csv','exact_final_line_v1',2048),('logiqa','logiqa_bbh18_20261110/per_question.csv','semantic_final_choice_v1',8192),('bbh','logiqa_bbh18_20261110/per_question.csv','semantic_final_choice_v1',8192)]:
  A['benchmarks'][bench]={'source':str(R/'资产/报告/phase13'/path),'parser':parser,'evaluation_token_cap':cap}
names={'gpqa':'GPQA','mmlupro':'MMLU-Pro','logiqa':'LogiQA','bbh':'BBH'}
panel_path=R/'tflt/.planning/phase13/logiqa_bbh18_20261110/formal1_20261110150825/package/panel.jsonl'
panel={x['source_index']:x for x in map(json.loads,panel_path.open())}
history=[];native=[]
for short,z in A['benchmarks'].items():
 bench=names[short];rows=list(csv.DictReader(Path(z['source']).open(encoding='utf-8-sig')))
 if short=='logiqa':rows=[x for x in rows if x['task']=='logiqa2']
 if short=='bbh':rows=[x for x in rows if x['task']!='logiqa2']
 for x in rows:
  if x['group_id'] not in A['reference_mapping']:continue
  history.append(dict(bench=bench,group_id=x['group_id'],identity=x['identity'],prediction=x['prediction'] or None,outcome=x['outcome'],raw_path=x['raw_path'],parser=z['parser'],evaluation_token_cap=z['evaluation_token_cap'],source_table=z['source']))
  if x['group_id']!='Native':continue
  r=json.loads(Path(x['raw_path']).read_text());opts=r.get('choices');labels=r.get('choice_labels')
  if r.get('task')=='logiqa2':opts=panel[r['source_index']]['options'];labels=['A','B','C','D']
  elif 'answer_spec' in r:
   spec=r['answer_spec']
   if spec['kind']=='literal':opts=None;labels=spec['values']
   else:opts=[v['text'] for v in spec['options']];labels=[v['label'] for v in spec['options']]
  native.append(dict(bench=bench,identity=x['identity'],raw_path=x['raw_path'],options=opts,labels=labels,task=r.get('task',short),source_index=r['source_index']))
for name,rows in [('history_predictions.jsonl',history),('native_inputs.jsonl',native)]:
 with (O/name).open('w') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
assert len(history)==(448+1203+256+256)*8
assert len(native)==448+1203+256+256
print(json.dumps(dict(history_predictions=len(history),native_inputs=len(native),gold_copied=False)))
