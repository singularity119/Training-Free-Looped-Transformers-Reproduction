"""Read-only historical source/identity audit. No new output, gold join or inference."""
import csv,json,collections,datetime
from pathlib import Path
ROOT=Path('/Users/singularity/Desktop/tflt_digai');OUT=Path(__file__).resolve().parent
SOURCES={
 'gpqa':('资产/报告/phase13/gpqa_B_final_20261116/final_per_question.csv',448,'exact_final_line_v1',8192),
 'mmlupro':('资产/报告/phase13/mmlupro_B_2048_all18_20261116/per_question.csv',1203,'exact_final_line_v1',2048),
 'logiqa':('资产/报告/phase13/logiqa_bbh18_20261110/per_question.csv',256,'semantic_final_choice_v1',8192),
 'bbh':('资产/报告/phase13/logiqa_bbh18_20261110/per_question.csv',256,'semantic_final_choice_v1',8192),
}
MAP={'Native':('native',None),'LoopK2':('loop',None),'K2_fixed_t0_lambda0.1':('fixed_t0',.1),'K2_fixed_t0_lambda0.5':('fixed_t0',.5),'K2_fixed_t0_lambda0.9':('fixed_t0',.9),'K2_current_t_lambda0.1':('current_t',.1),'C2':('current_t',.5),'K2_current_t_lambda0.9':('current_t',.9)}
fields=['identity','source_index','user_message','prompt','input_token_ids','choices','choice_labels','displayed_choice_indices','answer_spec','task','benchmark','source_dataset_index']
issues=[];results={};references=[]
for bench,(relative,n,parser,budget) in SOURCES.items():
 rows=list(csv.DictReader((ROOT/relative).open(encoding='utf-8-sig')))
 if bench=='logiqa':rows=[x for x in rows if x['task']=='logiqa2']
 if bench=='bbh':rows=[x for x in rows if x['task']!='logiqa2']
 by=collections.defaultdict(list)
 for x in rows:by[x['group_id']].append(x)
 native={};configs={};counts={};mismatches=collections.Counter();raw_ok=0
 for x in by['Native']:
  r=json.loads(Path(x['raw_path']).read_text());native[x['identity']]={k:r[k] for k in fields if k in r}
 expected=set(native);assert len(expected)==n
 for group,rs in by.items():
  ids=[x['identity'] for x in rs]
  if len(ids)!=n or len(set(ids))!=n or set(ids)!=expected:issues.append([bench,group,'identity_coverage'])
  counts[group]=len(rs)
  for x in rs:
   path=Path(x['raw_path'])
   if not path.is_file():issues.append([bench,group,x['identity'],'missing_raw',str(path)]);continue
   r=json.loads(path.read_text());raw_ok+=1
   if r['identity']!=x['identity'] or r['group_id']!=group:issues.append([bench,group,x['identity'],'raw_identity'])
   comparable={k:r[k] for k in fields if k in r}
   for k in set(comparable)|set(native[x['identity']]):
    if comparable.get(k)!=native[x['identity']].get(k):mismatches[k]+=1
   c=r['config'];configs[group]=c
   if r['status']!='OK' or r['max_new_tokens']!=8192 or r['target_gold_loaded'] is not False or r['effective_generation_config']['do_sample'] is not False:issues.append([bench,group,x['identity'],'generation_contract'])
   if group in MAP:
    policy,strength=MAP[group]
    if c['policy']!=policy or c['strength']!=strength or c['cache_strategy']!='first' or c['decode_mode']!='full' or (group!='Native' and (c['k']!=2 or c['window_inclusive']!=[15,18])):issues.append([bench,group,x['identity'],'group_contract'])
    references.append(dict(bench=bench,identity=x['identity'],group_id=group,policy=policy,strength=strength,parser=parser,evaluation_token_cap=budget,generation_token_cap=8192,prediction=x['prediction'] or None,raw_path=str(path),source_table=str(ROOT/relative)))
  print(bench,group,len(rs),flush=True)
 if mismatches:issues.append([bench,'native_input_mismatches',dict(mismatches)])
 tasks=collections.Counter(x.get('task','') for x in by['Native'])
 results[bench]=dict(source=str(ROOT/relative),N=n,groups=len(by),rows=len(rows),raw_read=raw_ok,parser=parser,evaluation_token_cap=budget,generation_token_cap=8192,unique_native_identities=len(expected),group_counts=counts,native_task_counts=dict(tasks),input_fields_compared=fields,input_mismatches=dict(mismatches),reference_configs={k:configs[k] for k in MAP})
with (OUT/'reference_predictions.jsonl').open('w') as f:
 for x in references:f.write(json.dumps(x,ensure_ascii=False)+'\n')
summary=dict(completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='PASS' if not issues else 'ISSUES',scope='historical sources only; no new output gold read; no inference',benchmarks=results,reference_rows=len(references),reference_mapping=MAP,lambda_1_same_strength_svd=None,issues=issues)
(OUT/'history_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
lines=['# SFA首轮历史逐题对照核验','','历史输入一致性检查：'+summary['status']+'（仅技术核验，不是规划Gate PASS）','','|bench|N|历史配置数|逐条raw核验数|评分口径|评测token上限|','|---|---:|---:|---:|---|---:|']
for b,z in results.items():lines.append(f"|{b}|{z['N']}|{z['groups']}|{z['raw_read']}|{z['parser']}|{z['evaluation_token_cap']}|")
lines+=['','每个历史配置身份集合与本bench Native逐题相同，无重复。对每条raw与Native直接比较题ID/source_index、实际选项字段、完整prompt/user_message和input_token_ids；检查原生成8192、greedy、无gold加载。详细字段、配置和异常见history_audit.json。','', 'reference_predictions.jsonl仅含Native、LoopK2及两种policy各λ=.1/.5/.9的8组历史预测，不含gold或outcome；实际评分接口history_predictions.jsonl含历史outcome、不含gold。current_t .5明确映射C2；两种λ=1均没有同强度SVD，记NA。SFA m1和m2均使用同一相应SVD对照。','', '模型来源仍为历史UNVERIFIED_OSS_COPY；本核验确认记录一致，不能升级为权重来源已验证。新SFA输入尚需与这些历史Native原文及token IDs逐题直接比较。','', '未重新评分历史、未读新输出gold、未采集推理、未修改历史工件。']
if issues:lines+=['','异常：',json.dumps(issues,ensure_ascii=False)]
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(status=summary['status'],reference_rows=len(references),issues=issues),ensure_ascii=False))
