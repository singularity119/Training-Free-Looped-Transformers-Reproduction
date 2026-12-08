# -*- coding: utf-8 -*-
import json,csv,collections,datetime,shutil
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[3];P=B.parent/'logiqa_bbh18_20261110';O=R/'资产/报告/phase13/logiqa_bbh18_prompt_parsers_20261116'
rows=[json.loads(l) for l in (B/'predictions_with_literal_sealed.jsonl').open()];seal=json.loads((B/'seal.json').read_text());assert seal['gold_read'] is False and len(rows)==9216
# Prediction seal must exist before the first gold read in this reparse.
gold_started=datetime.datetime.now(datetime.timezone.utc).isoformat();gm={x['identity']:x['target'].strip('()') for x in json.loads((R/'资产/报告/phase13/gate_d_20261103T0215/gold_mapping.json').read_text())['mapping']}
groups=json.loads((P/'formal1_20261110150825/package/plan_manifest.json').read_text())['groups'];tasks=['logical_deduction_five_objects','tracking_shuffled_objects_five_objects','boolean_expressions','date_understanding'];scopes={'LogiQA':['logiqa2'],'BBH_4tasks':tasks,'BBH_3choice_tasks':[t for t in tasks if t!='boolean_expressions'],**{t:[t] for t in tasks}}
per=[]
for x in rows:
 for parser,key in [('semantic_final_choice_v1','semantic'),('prompt_terminal_exact_v1','exact')]:
  applicable=True;p=x['literal'] if parser=='prompt_terminal_exact_v1' and not x['exact_applicable'] else x[key]
  rule='semantic_final_choice_v1' if parser=='semantic_final_choice_v1' else x['strict_rule']
  per.append({k:x[k] for k in ['id','group_id','identity','task','origin','raw_path','truncated']}|dict(parser=parser,rule=rule,applicable=applicable,prediction=p,gold=gm[x['identity']],outcome='NA' if not applicable else 'U' if p is None else 'C' if p==gm[x['identity']] else 'W'))
table=[];paired=[]
for parser in ['semantic_final_choice_v1','prompt_terminal_exact_v1']:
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
'语义最终选择v1复用已封存预测，重新核验原始输出、复核全文/选项/证据和预测一致性；9030自动、186复核，沿用历史147种文本复核及7项上下文补查，不声称本次逐字人工重读所有输出。按用户纠正后的prompt模板严格解析，从原文重新提取并独立字面匹配复核。新预测先封存再关联gold；已看过旧口径聚合结果，属于事后重解析，不是独立盲实验。',
'',
'用户纠正：严格解析按prompt的输出规范。LogiQA仅rstrip后末行fullmatch Answer: \(([A-Z])\)。BBH字母题仅rstrip后输出末尾匹配answer is (X).；布尔题末尾匹配answer is True.或answer is False.，answer前须为文本起点或一个空格。匹配大小写、括号、空格与句点，不清理Markdown，不接受额外尾文，无语义回退。前缀So the等不作为匹配条件；示例推理和答案同处一行，因此BBH允许答案短语前存在推理。prompt_terminal_exact_v1仅为本次按任务模板分派的严格口径，不冒称原Final answer格式v1。BBH四任务各64题、总256，等权macro等于micro；另列三字母任务192题。',
'',
'N固定，C+W+U=N，ACC=C/N，U保留分母；所有差值单位pp；不新增显著性检验。原始输出和历史结果保留。','']
for scope in scopes:
 lines+=['## '+scope,'','|配置|解析方式|C/N|W|U|ACC%|ΔNative pp|Δ同K Loop pp|','|---|---|---:|---:|---:|---:|---:|---:|']
 for g in groups:
  for z in table:
   if z['scope']==scope and z['group_id']==g['group_id']:
    d='—' if z['delta_same_K_Loop_pp'] is None else f"{z['delta_same_K_Loop_pp']:+.3f}";name='语义v1' if z['parser']=='semantic_final_choice_v1' else 'prompt模板严格'
    lines.append(f"|{z['group_id']}|{name}|{z['C']}/{z['N']}|{z['W']}|{z['U']}|{z['ACC_pct']:.3f}|{z['delta_Native_pp']:+.3f}|{d}|")
 lines.append('')
lines+=['## 核验','全部导出逐题CSV独立复计C/W/U通过；语义结果与既有封存评分108行一致。各配置题集及生成预算已核对；补缺来源列保留于per_question.csv，可按origin定位5086906自身记录。','']
(O/'REPORT.md').write_text('\n'.join(lines));(O/'audit.json').write_text(json.dumps(dict(rows=len(rows),scoring_rows=len(table),gold_started=gold_started,seal=seal,independent_counts_pass=True,semantic_existing_summary_match=True),indent=2))
for n in ['prepare.py','score.py','seal.json','predictions_with_literal_sealed.jsonl']:shutil.copy2(B/n,O/n)
print(json.dumps([x for x in table if x['scope'] in ['LogiQA','BBH_3choice_tasks','BBH_4tasks']],ensure_ascii=False))
