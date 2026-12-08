# -*- coding: utf-8 -*-
import re,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3];O=R.parent/'资产/报告/phase13/s2_logiqa_bbh_20261103'
RULES={'name':'S2_task_generalized_v1','scope':'whole raw completion','markers':['Final answer:','Answer:','So the answer is'],'payload':'bare or parenthesized legal label/literal; optional terminal punctuation; case insensitive','decision':'exactly one distinct canonical value among matching valid lines; conflicting valid values -> U; no match -> U','invalid_lines':'not matching valid-line grammar are ignored, as in original S2','no_markdown_cleanup':True,'no_option_text_mapping':True,'no_last_answer_override':True,'gold_used_for_extraction':False,'posthoc':True}
(H/'generalized_rules.json').write_text(json.dumps(RULES,ensure_ascii=False,indent=2)+'\n')
def extract(text,spec):
 values=spec.get('values') or spec.get('labels') or [x['label'] for x in spec['options']];canon={v.casefold():v for v in values};v='|'.join(re.escape(x) for x in sorted(values,key=len,reverse=True));pattern=r'(?:final[ \t]+answer[ \t]*[:：]|answer[ \t]*[:：]|so[ \t]+the[ \t]+answer[ \t]+is)[ \t]*(?:\([ \t]*('+v+r')[ \t]*\)|('+v+r'))[ \t]*[.!;,．！。]?';found=[]
 for i,line in enumerate(text.splitlines(),1):
  m=re.fullmatch(pattern,line.strip(),re.I)
  if m:found.append({'line':i,'text':line,'value':canon[(m[1] or m[2]).casefold()]})
 unique={x['value'] for x in found};return {'prediction':next(iter(unique)) if len(unique)==1 else None,'status':'valid' if len(unique)==1 else 'conflict' if unique else 'no_match','matches':found}
for text,spec,want in [('Answer: C',{'labels':list('ABCD')},'C'),('So the answer is (F).',{'labels':list('ABCDEF')},'F'),('Answer: true.',{'values':['False','True']},'True'),('Answer: A\nFinal answer: (A)',{'labels':list('ABCD')},'A'),('Answer: A\nAnswer: B',{'labels':list('ABCD')},None),('Answer: C because...',{'labels':list('ABCD')},None),('Answer: **C**',{'labels':list('ABCD')},None)]:assert extract(text,spec)['prediction']==want
# Extraction pass uses only the sealed raw manifest and public answer_spec.
sealed=[json.loads(s) for s in (R/'.planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl').read_text().splitlines()];out=[]
for x in sealed:
 if x['stratum']=='gpqa_main':continue
 raw=json.load(open(x['raw_record']));assert raw['identity']==x['identity'];out.append({'identity':x['identity'],'arm':x['cell_key'],'stratum':x['stratum'],'raw_record':x['raw_record'],'extraction':extract(raw['raw_completion'],raw['answer_spec'])})
assert len(out)==len({(x['identity'],x['arm']) for x in out})==3072
(H/'generalized_extractions.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
# Join existing frozen gold only after extraction is written.
old={(x['identity'],x['arm']):x for x in json.load(open(R.parent/'资产/报告/phase13/gate_d_20261103T0215/per_item.json'))}
for x in out:
 o=old[x['identity'],x['arm']];g=o['gold'].strip('()');x.update(gold=g,correct=x['extraction']['prediction']==g,old_correct=o['correct'],old_extractable=o['extractable'])
arms=['Native','LoopK2','C2','A','B','B-MN'];tasks=sorted({x['stratum'] for x in out if x['stratum']!='logiqa2'});tables=[]
for b in ['LogiQA','BBH']+tasks:
 for a in arms:
  z=[x for x in out if x['arm']==a and (x['stratum']=='logiqa2' if b=='LogiQA' else x['stratum']!='logiqa2' if b=='BBH' else x['stratum']==b)];n=len(z);assert n==(256 if b in ['LogiQA','BBH'] else 64);c=sum(x['correct'] for x in z);u=sum(x['extraction']['prediction'] is None for x in z);tables.append({'benchmark':b,'arm':a,'N':n,'C':c,'W':n-c-u,'U':u,'ACC':100*c/n,'old_C':sum(x['old_correct'] for x in z),'old_extractable':sum(x['old_extractable'] for x in z),'conflict':sum(x['extraction']['status']=='conflict' for x in z),'no_match':sum(x['extraction']['status']=='no_match' for x in z)})
for name,data in [('generalized_scored_rows.json',out),('generalized_summary.json',tables)]:(H/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
lines=['# 本阶段LogiQA/BBH：S2推广版事后重评分','','用户2026-11-03授权推广。规则保留S2全文一致性原则，支持实际任务终答标记Final answer:/Answer:/So the answer is及公开合法答案集；接受裸值、括号值、可选末标点、大小写不敏感。多条有效答案一致接受，冲突或无有效匹配为U。格式不匹配行忽略，和旧S2相同。未加入Markdown清理、选项文字映射、最后一次覆盖或人工恢复。此为自定义推广版，非原冻结v1，也非原GPQA S2逐字复用。','','|组|LogiQA原v1|LogiQA S2推广|U|BBH原v1|BBH S2推广|U|','|---|---:|---:|---:|---:|---:|---:|']
for a in arms:
 l=next(x for x in tables if x['benchmark']=='LogiQA' and x['arm']==a);b=next(x for x in tables if x['benchmark']=='BBH' and x['arm']==a);lines.append(f"|{a}|{l['old_C']}/256 ({100*l['old_C']/256:.2f}%)|{l['C']}/256 ({l['ACC']:.2f}%)|{l['U']}|{b['old_C']}/256 ({100*b['old_C']/256:.2f}%)|{b['C']}/256 ({b['ACC']:.2f}%)|{b['U']}|")
lines+=['','U为提取未决，按未判对保留256分母，ACC=C/N。BBH限本阶段冻结四任务各64题；等样本数使合并ACC等于四任务macro平均，不代表完整BBH。','','|BBH子任务|Native|LoopK2|C2|A|B|B-MN|','|---|---:|---:|---:|---:|---:|---:|']
for task in tasks:lines.append('|'+task+'|'+'|'.join(f"{x['C']}/64 ({x['ACC']:.2f}%)" for x in tables if x['benchmark']==task)+'|')
lines+=['','未运行模型、未覆盖原raw/parser/评分，未新增显著性比较。仅解析口径改变，不可称推理能力提升。逐条提取、匹配原行、冲突类别及计分均保存在对应.planning/phase13/s2_logiqa_bbh/20261103/generalized_*文件。']
(O/'S2推广版.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
