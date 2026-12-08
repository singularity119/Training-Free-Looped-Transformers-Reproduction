import json,csv,hashlib,collections,re,shutil,datetime
from pathlib import Path
b=Path(__file__).parent;old=b.parent/'mmlupro10_20261110/scoring_20261110';out=Path('/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/mmlupro_two_parser_20261116')
def read(p):return [json.loads(l) for l in p.open()]
def csvwrite(n,rs):
 with (out/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
seal=json.loads((b/'prediction_seal.json').read_text());assert hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest()==seal['sha256']
r=read(b/'sealed_predictions.jsonl');gold={x['identity']:chr(65+x['answer_index']) for x in read(old/'gold_join.jsonl')};prior={(x['group_id'],x['identity']):x['prediction'] for x in read(old/'sealed_predictions.jsonl')}
manifest=json.loads((old.parent/'formal1_20261110024825/package/plan_manifest.json').read_text());groups=manifest['groups'];out.mkdir(exist_ok=False)
pq=[];diff=[];reason_counts=collections.Counter()
for x in r:
 raw=json.loads(Path(x['raw_path']).read_text());t=raw['raw_completion'];last=t.rstrip().split('\n')[-1];v=prior[x['group_id'],x['identity']]
 z={k:x[k] for k in ['group_id','identity','category','A','B','A_source','truncated','raw_path']};z['original_v1']=v;z['gold']=gold[x['identity']]
 for k in ['A','B','original_v1']:z[k+'_outcome']='U' if z[k] is None else 'C' if z[k]==z['gold'] else 'W'
 z['A_diff_v1']=x['A']!=v;z['B_diff_v1']=x['B']!=v;z['A_diff_B']=x['A']!=x['B']
 reason='same_prediction'
 if z['A_diff_B']:
  if x['A'] is None and x['B'] is not None:reason='strict_line_accepted_but_semantic_review_unresolved'
  elif x['B'] is None:
   if x['truncated']:reason='truncated_no_exact_terminal_line'
   elif last.startswith(('**','###','##','#','__')):reason='markdown_terminal_line'
   elif last.startswith(' ') or last.startswith('\t'):reason='leading_whitespace'
   elif re.search(r'Final answer:\s*\([A-Z]\)',last):reason='extra_text_or_punctuation_on_terminal_line'
   else:reason='other_terminal_text_or_format'
  else:reason='different_nonnull_labels'
  reason_counts[reason]+=1
 z['A_B_reason']=reason;pq.append(z)
 if z['A_diff_B'] or z['A_diff_v1'] or z['B_diff_v1']:diff.append({**z,'last_line':last,'A_reason':x.get('A_evidence',{}).get('reason','GPQA safe automatic'),'completion_tail':t[-1800:]})
summary=[]
for g in groups:
 a=[x for x in pq if x['group_id']==g['group_id']];assert len(a)==1203
 z=dict(group_id=g['group_id'],k=g['k'],policy=g['policy'],N=len(a))
 for view in ['A','B']:
  for k in ['C','W','U']:z[view+'_'+k]=sum(x[view+'_outcome']==k for x in a)
  z[view+'_ACC']=z[view+'_C']/len(a);z[view+'_diff_v1']=sum(x[view+'_diff_v1'] for x in a)
 z['A_minus_B_pp']=100*(z['A_C']-z['B_C'])/1203;summary.append(z)
by={x['group_id']:x for x in summary};comparisons=[]
for x in summary:
 ref='LoopK'+str(x['k']) if x['k'] else None
 for v in ['A','B']:
  x[v+'_delta_Native_pp']=100*(x[v+'_C']-by['Native'][v+'_C'])/1203
  x[v+'_delta_Loop_pp']=100*(x[v+'_C']-by[ref][v+'_C'])/1203 if ref else None
  for name in ['Native']+([ref] if ref else []):
   target={y['identity']:y[v+'_outcome'] for y in pq if y['group_id']==x['group_id']};reference={y['identity']:y[v+'_outcome'] for y in pq if y['group_id']==name}
   gain=sum(target[i]=='C' and reference[i]!='C' for i in target);loss=sum(target[i]!='C' and reference[i]=='C' for i in target)
   comparisons.append(dict(group_id=x['group_id'],view=v,reference=name,gain=gain,loss=loss,delta_pp=100*(gain-loss)/1203))
csvwrite('summary.csv',summary);csvwrite('per_question.csv',pq);csvwrite('differences.csv',diff);csvwrite('comparisons.csv',comparisons)
meta=dict(prediction_seal=seal,scored_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),A_diff_v1=sum(x['A_diff_v1'] for x in pq),B_diff_v1=sum(x['B_diff_v1'] for x in pq),A_diff_B=sum(x['A_diff_B'] for x in pq),A_B_reasons=reason_counts)
(out/'analysis.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
for n in ['RULES.md','parsers.py','prepare.py','review_and_seal.py','score.py','source_index.jsonl','preparation.json','prediction_seal.json','sealed_predictions.jsonl','all_reuse_audit.jsonl','new_reviews.jsonl','gpqa_RULES.original.md','gpqa_extract.original.py']:shutil.copy2(b/n,out/n)
lines=['# MMLU-Pro 18组：GPQA标准与严格末行重解析','', '原8192生成预算，1203题×18组=21654条；预检128+正式21526，无重复或遗漏。A复刻GPQA Gate G保守自动流程并衔接语义复核；B仅raw_completion.rstrip()后末行精确匹配 `Final answer: (X)`。X必须是本题合法大写选项。两套主ACC均为C/1203，U保留分母。','', '|配置|N|A C/W/U|A ACC|B C/W/U|B ACC|A−B pp|','|---|---:|---|---:|---|---:|---:|']
for x in summary:lines.append(f"|{x['group_id']}|1203|{x['A_C']}/{x['A_W']}/{x['A_U']}|{100*x['A_ACC']:.3f}%|{x['B_C']}/{x['B_W']}/{x['B_U']}|{100*x['B_ACC']:.3f}%|{x['A_minus_B_pp']:+.3f}|")
lines+=['','C2=K2 current-t λ=0.5；F3=K3 fixed-t0 λ=0.9。A/B/B-MN是实验配置ID，和此处解析口径A/B不同。','', '## 相对基线（百分点）','', '|配置|A−Native|A−同K Loop|B−Native|B−同K Loop|','|---|---:|---:|---:|---:|']
for x in summary:
 vals=[x[k] for k in ['A_delta_Native_pp','A_delta_Loop_pp','B_delta_Native_pp','B_delta_Loop_pp']];lines.append('|'+x['group_id']+'|'+'|'.join('—' if v is None else f'{v:+.3f}' for v in vals)+'|')
lines+=['','## 复核和差异','',f"A来源：{dict(seal['A_sources'])}。历史复核复用{seal['reused_rows']}条，来自{seal['reused_unique']}个历史复核ID；逐条核对完整completion、选项、截断状态、证据子串及相同输入的一致性。新增匿名复核5条（4份独特文本）。已知语义复核优先于仅末行自动候选，保留既有冲突/撤回裁定。",'',f"相对原MMLU v1预测，A改变{meta['A_diff_v1']}条，B改变{meta['B_diff_v1']}条；A与B不同{meta['A_diff_B']}条。各组差异计数见summary.csv；全部差异、原文末行、复核理由和末段见differences.csv。",'', 'A/B主要差异原因：'+json.dumps(reason_counts,ensure_ascii=False),'','预测封存后才关联gold与旧逐题预测。历史汇总已见，因此是事后重解析，不是新的独立盲实验。复核以末段及必要展开为主，未声称逐字人工审阅全部生成推理。B是纯格式规则，前文语义冲突和truncated标志均不否决完整匹配末行；因此B可能比A的U更少、ACC更高，不代表其语义判断更可靠。','', '未运行推理、训练或云提交，未覆盖原历史结果。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2));print(json.dumps(meta,indent=2))
