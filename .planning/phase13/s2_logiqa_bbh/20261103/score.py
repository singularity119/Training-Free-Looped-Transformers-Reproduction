# -*- coding: utf-8 -*-
import ast,re,json
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];O=R.parent/'资产/报告/phase13/s2_logiqa_bbh_20261103';O.mkdir(exist_ok=True)
s=ast.parse((R/'src/tflt/loopscope/phase11_s2.py').read_text());f=next(x for x in s.body if isinstance(x,ast.FunctionDef) and x.name=='extract_s2');p=ast.parse((R/'src/tflt/loopscope/phase11_posthoc.py').read_text());pattern=next(ast.literal_eval(x.value) for x in p.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='S1_PATTERN' for t in x.targets));ns={'re':re,'S1_PATTERN':pattern};exec(compile(ast.Module(body=[f],type_ignores=[]),'<exact S2>','exec'),ns)
old=json.load(open(R.parent/'资产/报告/phase13/gate_d_20261103T0215/per_item.json'));rows=[]
for x in old:
 if x['stratum']=='gpqa_main':continue
 raw=json.load(open(x['raw_record']));assert raw['identity']==x['identity'];ex=ns['extract_s2'](raw['raw_completion']);pred=ex['predicted_label'];gold=x['gold'].strip('()');rows.append({**x,'old_correct':x['correct'],'prediction_S2':pred,'correct_S2':pred==gold,'S2':ex,'gold_in_S2_vocabulary':gold in 'ABCD' and len(gold)==1})
assert len(rows)==3072 and len({(x['identity'],x['arm']) for x in rows})==3072
arms=['Native','LoopK2','C2','A','B','B-MN'];tasks=sorted({x['stratum'] for x in rows if x['stratum']!='logiqa2'});tables=[]
for bench in ['LogiQA','BBH']+tasks:
 for arm in arms:
  rr=[x for x in rows if x['arm']==arm and (x['stratum']=='logiqa2' if bench=='LogiQA' else x['stratum']!='logiqa2' if bench=='BBH' else x['stratum']==bench)];n=len(rr);assert n==(256 if bench in ['LogiQA','BBH'] else 64);c=sum(x['correct_S2'] for x in rr);u=sum(x['prediction_S2'] is None for x in rr)
  tables.append({'benchmark':bench,'arm':arm,'N':n,'C':c,'W':n-c-u,'U':u,'ACC':100*c/n,'old_C':sum(x['old_correct'] for x in rr),'GT_outside_AD':sum(not x['gold_in_S2_vocabulary'] for x in rr)})
for name,data in [('rows.json',rows),('summary.json',tables),('rules.json',{'parser':'unchanged phase11_s2.extract_s2','pattern':pattern,'scope':'whole raw_completion','AD_only':True,'no_new_inference':True,'posthoc':True})]:(H/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
lines=['# LogiQA / BBH：原S2事后重评分','','原样使用GPQA旧S2的A–D终答行规则，未扩展到E/F或True/False。匹配全文，所有匹配行只有一个归一化字母才可提取；无匹配或冲突为U，按未判对保留总分母。未改原评分，未重跑模型。','','|组|LogiQA正确/256|ACC|U|BBH正确/256|ACC|U|','|---|---:|---:|---:|---:|---:|---:|']
for arm in arms:
 a=next(x for x in tables if x['benchmark']=='LogiQA' and x['arm']==arm);b=next(x for x in tables if x['benchmark']=='BBH' and x['arm']==arm);lines.append(f"|{arm}|{a['C']}|{a['ACC']:.2f}%|{a['U']}|{b['C']}|{b['ACC']:.2f}%|{b['U']}|")
lines+=['','BBH仅为本阶段冻结的四任务×64题，不是完整BBH。各任务等N，合并ACC等于四任务macro ACC。该S2不适配BBH完整答案空间，尤其boolean_expressions，分数不能解释成语义推理准确率。','','|BBH子任务|Native|LoopK2|C2|A|B|B-MN|','|---|---:|---:|---:|---:|---:|---:|']
for task in tasks:lines.append('|'+task+'|'+'|'.join(f"{x['C']}/64 ({x['ACC']:.2f}%)" for x in tables if x['benchmark']==task)+'|')
(O/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
