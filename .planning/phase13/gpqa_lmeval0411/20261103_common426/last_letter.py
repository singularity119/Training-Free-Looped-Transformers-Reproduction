# -*- coding: utf-8 -*-
import json,re,string,csv
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3];O=R.parent/'资产/报告/phase13/gpqa_lmeval0411_20261103_common426'
pattern=r'(?<![A-Za-z0-9_])([ABCD])(?![A-Za-z0-9_])';rx=re.compile(pattern)
cases={'Final answer: B':'B','(A) earlier. Final answer: B':'B','Answer C. No, choose D.':'D','DNA ABC A1 B_2':None,'A = x; then B is false':'B','answer: b':None}
for s,w in cases.items():
 m=rx.findall(s);assert (m[-1] if m else None)==w
base=json.loads((H/'scored_rows.json').read_text());out=[]
for x in base:
 raw=json.loads(Path(x['raw_record']).read_text());matches=list(rx.finditer(raw['raw_completion']));fallback=not matches;pred=matches[-1][1] if matches else x['filters']['flexible-extract']['output'];norm=pred.lower().translate(str.maketrans('','',string.punctuation));entry={k:x[k] for k in ['identity','panel_index','cell_key','gold','raw_record','truncated','S2_correct','correct']};entry.update(output=pred,correct_custom=norm==x['gold'].lower(),unusable_answer=norm not in list('abcd'),used_official_fallback=fallback,match_count=len(matches),match_span=list(matches[-1].span(1)) if matches else None,evidence=raw['raw_completion'][max(0,matches[-1].start()-100):matches[-1].end()+150] if matches else None,official_flexible_correct=x['filters']['flexible-extract']['correct']);out.append(entry)
table=[]
for arm in ['Native','LoopK2','C2','A','B','B-MN']:
 rr=[x for x in out if x['cell_key']==arm];n=len(rr);c=sum(x['correct_custom'] for x in rr);u=sum(x['unusable_answer'] for x in rr);table.append({'arm':arm,'N':n,'C':c,'ACC':100*c/n,'unusable_answer':u,'fallback_count':sum(x['used_official_fallback'] for x in rr),'delta_S2_pp':100*(c-sum(x['S2_correct'] for x in rr))/n,'delta_final_pp':100*(c-sum(x['correct'] for x in rr))/n,'delta_official_flexible_pp':100*(c-sum(x['official_flexible_correct'] for x in rr))/n})
k={x['identity']:x['correct_custom'] for x in out if x['cell_key']=='LoopK2'};c={x['identity']:x['correct_custom'] for x in out if x['cell_key']=='C2'};g=sum(c[i] and not k[i] for i in k);l=sum(k[i] and not c[i] for i in k);paired={'C2_only_correct':g,'Loop_only_correct':l,'both_correct':sum(c[i] and k[i] for i in k),'both_wrong':sum(not c[i] and not k[i] for i in k),'delta_pp':100*(g-l)/426}
for name,data in [('last_letter_rows.json',out),('last_letter_summary.json',table),('last_letter_paired.json',paired),('last_letter_rules.json',{'rule':'custom_last_standalone_uppercase_ABCD_first_v1','regex':pattern,'case_sensitive':True,'fallback':'official v0.4.11 flexible-extract with preprocessed actual-order choices','scope':'whole raw_completion; textual letter boundary, not tokenizer vocabulary token ID','synthetic_cases':cases})]:
 p=H/name;assert not p.exists();p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
with (O/'custom_last_letter.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
s=['# 新增自定义：全文最后独立选项字母优先','','按用户追加要求，优先取完整raw最后一个独立大写A/B/C/D，不要求括号/Final answer，也不检查否定或撤回；无匹配才沿用官方flexible-extract。本组不是官方v0.4.11 filter，也不是明确最终承诺规则。文本边界排除字母、数字、下划线内部字符，未按Qwen tokenizer token ID匹配。','',f'精确regex：`{pattern}`。固定共同426题、原gold，未运行模型。','','|组|N|正确|ACC|不可用|回退数|较旧S2 pp|较最终选择 pp|较官方flexible pp|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for t in table:s.append(f"|{t['arm']}|426|{t['C']}|{t['ACC']:.4f}%|{t['unusable_answer']}|{t['fallback_count']}|{t['delta_S2_pp']:+.4f}|{t['delta_final_pp']:+.4f}|{t['delta_official_flexible_pp']:+.4f}|")
s+=['',f'C2−Loop：{paired["delta_pp"]:+.4f}pp；C2独对{g}、Loop独对{l}、均对{paired["both_correct"]}、均错{paired["both_wrong"]}。无新增p值family。','','此规则会把末尾推理中的选项字母、数学变量或被否定候选也当答案；它是用户指定的机械敏感性分析，不保证语义上的最终选择。',f'逐条输出、匹配位置及上下文见[{H/"last_letter_rows.json"}]({H/"last_letter_rows.json"})；原官方评分及旧S2/最终选择产物均保留。']
(O/'自定义最后字母优先.md').write_text('\n'.join(s)+'\n')
p=O/'REPORT.md';p.write_text(p.read_text()+f'\n\n用户追加独立自定义组：[全文最后独立选项字母优先]({O/"自定义最后字母优先.md"})，不并入官方filter定义。\n');print(json.dumps({'table':table,'paired':paired},ensure_ascii=False,indent=2))
