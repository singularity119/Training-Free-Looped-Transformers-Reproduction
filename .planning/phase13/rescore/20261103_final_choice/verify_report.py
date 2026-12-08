import json,csv
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;P=H.parents[4]/'资产/报告/phase13/rescore_20261103_final_choice'
r=json.loads((P/'per_item.json').read_text());s=json.loads((P/'summary.json').read_text());cs=json.loads((P/'comparisons_combined.json').read_text());pred=json.loads((P/'predictions_before_gold.json').read_text())
assert len(r)==3840==len({(x['identity'],x['arm']) for x in r})
assert sum(x['prediction'] is None for x in r)==56
assert all(x['correct']==(x['prediction'] is not None and x['prediction']==x['gold']) for x in r)
assert all('gold' not in x for x in pred)
for x in s:
 rows=[a for a in r if a['arm']==x['arm'] and (a['stratum'] in ['gpqa_main'] if x['benchmark']=='GPQA' else a['stratum']=='logiqa2' if x['benchmark']=='LogiQA' else a['identity'].startswith('bbh/') if x['benchmark']=='BBH' else a['stratum']==x['benchmark'])]
 assert len(rows)==x['N'] and sum(a['correct'] for a in rows)==x['C']
 assert x['N']==x['C']+x['W']+x['U'] and x['parsed']==x['N']-x['U']
 x['manual_N']=sum(a['source'].startswith('manual_') for a in rows)
 x['manual_correct']=sum(a['correct'] for a in rows if a['source'].startswith('manual_'))
for x in cs:
 assert abs(x['delta_pp']-100*(x['wrong_to_right']-x['right_to_wrong'])/x['n'])<1e-10
(P/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
with (P/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in s for k in a)));w.writeheader();w.writerows(s)
v={'records':3840,'unique_pairs':3840,'unresolved':56,'source_counts':dict(Counter(a['source'] for a in r)),'summary_rows_checked':len(s),'paired_comparisons_checked':15,'holm_significant':sum(x['reject_holm_05'] for x in cs),'status':'PASS','limits':'脚本验证计数和配对算术；不声称独立人工重审全部语义'}
(H/'verification.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
pro=json.loads((P/'provenance.json').read_text());pro['manual_final_choice_review']=str(H/'review_66.json');pro['rules']=str(H/'RULES.md');(P/'provenance.json').write_text(json.dumps(pro,ensure_ascii=False,indent=2)+'\n')
lines=['# Phase13 已有输出：明确最终选择重评分','', '本报告是原640题×6组的事后敏感性分析，非GPQA Main448扩展结果。保留原严格主结果；无新推理。规则和完整预测先保存，再关联既有gold；历史gold已见，不宣称全新盲实验。','', '## ACC与未决','', '|基准|组|C/N|ACC%|未决U|上下界%|严格ACC%|差值pp|纯自动ACC%|人工条数|','|---|---|---:|---:|---:|---|---:|---:|---:|---:|']
for x in s[:18]:lines.append(f"|{x['benchmark']}|{x['arm']}|{x['C']}/{x['N']}|{x['acc_pct']:.4f}|{x['U']}|{x['bounds_pct'][0]:.4f}–{x['bounds_pct'][1]:.4f}|{x['strict_acc_pct']:.4f}|{x['delta_strict_pp']:+.4f}|{x['auto_acc_pct']:.4f}|{x['manual_N']}|")
lines+=['','BBH主指标为四任务等权macro，各任务64题，故本面板等于micro。未决按未判对计错，界限不是置信区间。不池化三个基准。','', '## 来源与解释','', '3774条沿用保守版本，66条未决统一复查；新增10条明确末尾选择（8正确、2错误），剩56条保留未决。15条原人工日期终答和10条新增裁定共25条，纯自动视图排除这些人工答案并保持分母。保留原成功规范提取中的13条truncated，属于继承局限。复查27条原成功scan警示的末尾选择，未改变预测；未声称逐字独立人工重审全部3840。','', 'GPQA、LogiQA的ACC与保守版不变，LogiQA新增明确答案错误仍计错。BBH提高来自格式和最终选择解释，不能归因于模型新获得推理能力。','', '## 原15项比较复算','', '|基准|比较|差值pp|95%配对bootstrap CI|Holm p|未决差值范围pp|','|---|---|---:|---|---:|---|']
for x in cs:lines.append(f"|{x['benchmark']}|{x['treatment']}−{x['reference']}|{x['delta_pp']:+.4f}|{x.get('bootstrap_ci95_pp',x.get('ci95_pp'))}|{x['p_holm_15']:.6f}|{x['unresolved_delta_bounds_pp']}|")
lines+=['','15项均无Holm显著结果。GPQA未决较多，未决分配可能改变比较方向与推断，不据此宣称等价、无语义收益或稳定排名。纯自动视图单列comparisons_automatic_only.json，不能合并挑显著项。','', '统计沿原算法：配对bootstrap10000/seed20261102，GPQA和LogiQA exact McNemar；BBH四任务内配对置换100000/seed20261103，15项为一个Holm family。','', '## BBH任务表','', '|任务|组|C/N|ACC%|U|','|---|---|---:|---:|---:|']
for x in s[18:]:lines.append(f"|{x['benchmark']}|{x['arm']}|{x['C']}/{x['N']}|{x['acc_pct']:.4f}|{x['U']}|")
lines+=['','逐题、来源、上下界及自动视图见同目录JSON/CSV；规则、review_66原文证据和脚本验证见仓库.planning/phase13/rescore/20261103_final_choice。保守中间版rescore_20261103_existing保留。']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(v,ensure_ascii=False))
print('comparison keys',list(cs[0]))
