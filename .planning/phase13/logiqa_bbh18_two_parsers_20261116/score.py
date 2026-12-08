# -*- coding: utf-8 -*-
import json,csv,collections,datetime,shutil
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[3];P=B.parent/'logiqa_bbh18_20261110';O=R/'资产/报告/phase13/logiqa_bbh18_two_parsers_20261116'
rows=[json.loads(l) for l in (B/'predictions_with_literal_sealed.jsonl').open()];seal=json.loads((B/'seal.json').read_text());assert seal['gold_read'] is False and len(rows)==9216
# Prediction seal must exist before the first gold read in this reparse.
gold_started=datetime.datetime.now(datetime.timezone.utc).isoformat();gm={x['identity']:x['target'].strip('()') for x in json.loads((R/'资产/报告/phase13/gate_d_20261103T0215/gold_mapping.json').read_text())['mapping']}
groups=json.loads((P/'formal1_20261110150825/package/plan_manifest.json').read_text())['groups'];tasks=['logical_deduction_five_objects','tracking_shuffled_objects_five_objects','boolean_expressions','date_understanding'];scopes={'LogiQA':['logiqa2'],'BBH_4tasks':tasks,'BBH_3choice_tasks':[t for t in tasks if t!='boolean_expressions'],**{t:[t] for t in tasks}}
per=[]
for x in rows:
 for parser,key in [('semantic_final_choice_v1','semantic'),('exact_by_domain_v1','exact')]:
  applicable=True;p=x['literal'] if parser=='exact_by_domain_v1' and not x['exact_applicable'] else x[key]
  rule='semantic_final_choice_v1' if parser=='semantic_final_choice_v1' else 'exact_final_line_v1' if x['exact_applicable'] else 'exact_final_literal_v1'
  per.append({k:x[k] for k in ['id','group_id','identity','task','origin','raw_path','truncated']}|dict(parser=parser,rule=rule,applicable=applicable,prediction=p,gold=gm[x['identity']],outcome='NA' if not applicable else 'U' if p is None else 'C' if p==gm[x['identity']] else 'W'))
table=[];paired=[]
for parser in ['semantic_final_choice_v1','exact_by_domain_v1']:
 for scope,ts in scopes.items():
  sub=[x for x in per if x['parser']==parser and x['task'] in ts];by={(x['group_id'],x['identity']):x for x in sub};expected=256 if scope=='LogiQA' else 64*len(ts)
  for g in groups:
   a=[x for x in sub if x['group_id']==g['group_id']];assert len(a)==expected and len({x['identity'] for x in a})==expected
   c=collections.Counter(x['outcome'] for x in a);assert sum(c[k] for k in 'CWU')==expected
   ref='LoopK'+str(g['k']) if g['k'] else None
   z=dict(parser=parser,scope=scope,group_id=g['group_id'],N=expected,C=c['C'],W=c['W'],U=c['U'],ACC_pct=100*c['C']/expected,delta_Native_pp=0.,delta_same_K_Loop_pp=None)
   for key,base in [('delta_Native_pp','Native'),('delta_same_K_Loop_pp',ref)]:
    if base is None:continue
    gain=sum(x['outcome']=='C' and by[base,x['identity']]['outcome']!='C' for x in a);loss=sum(x['outcome']!='C' and by[base,x['identity']]['outcome']=='C' for x in a);z[key]=100*(gain-loss)/expected
    paired.append(dict(parser=parser,scope=scope,group_id=g['group_id'],reference=base,N=expected,gain=gain,loss=loss,delta_pp=z[key]))
   table.append(z)
O.mkdir(exist_ok=False)
def write(n,data):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
write('summary.csv',table);write('per_question.csv',per);write('paired.csv',paired)
# Independent exported CSV recount and comparison against already sealed semantic result.
export=list(csv.DictReader((O/'per_question.csv').open(encoding='utf-8-sig')))
for z in table:
 a=[x for x in export if x['parser']==z['parser'] and x['group_id']==z['group_id'] and x['task'] in scopes[z['scope']]];c=sum(x['prediction']==x['gold'] for x in a);u=sum(not x['prediction'] for x in a);assert (c,len(a)-c-u,u)==(z['C'],z['W'],z['U'])
old=list(csv.DictReader((R/'资产/报告/phase13/logiqa_bbh18_20261110/summary.csv').open(encoding='utf-8-sig')))
for z in table:
 if z['parser']=='semantic_final_choice_v1' and z['scope']!='BBH_3choice_tasks':
  scope='BBH_macro' if z['scope']=='BBH_4tasks' else z['scope'];v=next(x for x in old if x['scope']==scope and x['configuration']==z['group_id']);assert all(int(v[k])==z[k] for k in ['N','C','W','U'])
lines=['# 5086906所属LogiQA/BBH 18组：两种答案解析结果',
'',
'范围：完整有效合并结果9216条，formal1=3308、repair2=3072、任务5086906/repair5=2836。不是把9216条都归于5086906单次运行。全部原8192生成上限，无新增截断或推理。',
'',
'语义最终选择v1复用已封存预测，重新核验原始输出、复核全文/选项/证据和预测一致性；9030自动、186复核，沿用历史147种文本复核及7项上下文补查，不声称本次逐字人工重读所有输出。精确末行答案v1从原文重新提取，独立字面匹配复核。预测先封存后gold关联。',
'',
'用户明确授权独立精确末行字面值v1（exact_final_literal_v1）：对boolean_expressions仅rstrip后末行fullmatch Final answer: (True|False)，不带括号、不容忍其它格式、无语义回退。字母题保持exact_final_line_v1不变。exact_by_domain_v1是汇总标识：按题目原生答案域选择字母v1或literal v1，不按是否匹配回退。BBH四任务等权macro，各64题、共256题，等于micro；另列三字母任务192题对照。literal规则单独封存后才读取gold。',
'',
'N固定，C+W+U=N，ACC=C/N，U保留分母；所有差值单位pp；不新增显著性检验。原始输出和历史结果保留。','']
for scope in scopes:
 lines+=['## '+scope,'','|配置|解析方式|C/N|W|U|ACC%|ΔNative pp|Δ同K Loop pp|','|---|---|---:|---:|---:|---:|---:|---:|']
 for g in groups:
  for z in table:
   if z['scope']==scope and z['group_id']==g['group_id']:
    d='—' if z['delta_same_K_Loop_pp'] is None else f"{z['delta_same_K_Loop_pp']:+.3f}";name='语义v1' if z['parser']=='semantic_final_choice_v1' else '精确末行（按答案域）'
    lines.append(f"|{z['group_id']}|{name}|{z['C']}/{z['N']}|{z['W']}|{z['U']}|{z['ACC_pct']:.3f}|{z['delta_Native_pp']:+.3f}|{d}|")
 lines.append('')
lines+=['## 核验','全部导出逐题CSV独立复计C/W/U通过；语义结果与既有封存评分108行一致。各配置题集及生成预算已核对；补缺来源列保留于per_question.csv，可按origin定位5086906自身记录。','']
(O/'REPORT.md').write_text('\n'.join(lines));(O/'audit.json').write_text(json.dumps(dict(rows=len(rows),scoring_rows=len(table),gold_started=gold_started,seal=seal,independent_counts_pass=True,semantic_existing_summary_match=True),indent=2))
for n in ['prepare.py','score.py','seal.json','predictions_sealed.jsonl','seal_literal.py','literal_seal.json','predictions_with_literal_sealed.jsonl']:shutil.copy2(B/n,O/n)
print(json.dumps([x for x in table if x['scope'] in ['LogiQA','BBH_3choice_tasks','BBH_4tasks']],ensure_ascii=False))
