import json,csv
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];B=R/'.planning/phase13/gpqa_full/expand_20261103T024500Z';O=R.parent/'资产/报告/phase13/gpqa_partial_parse_20261103_snapshot'
def read(n):return json.loads((H/n).read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 rows=read('script_predictions.json');blind={x['review_id']:x for x in read('blind_review.json')};reviews=sum([read('review_'+a+'.json') for a in 'abc'],[])
 assert len(reviews)==len(blind)==141 and {x['review_id'] for x in reviews}==set(blind)
 byreview={x['review_id']:x for x in reviews}
 for r in rows:
  if r['prediction'] is None:
   v=byreview[r['review_id']];assert v['prediction'] in [None,'A','B','C','D']
   assert v['reason'] and v['evidence']
   assert isinstance(v['evidence'],str) and v['evidence'] in blind[r['review_id']]['text']
   r.update(prediction=v['prediction'],source='manual_difficult_case_v1',manual_reason=v['reason'],manual_evidence=v['evidence'])
 members=read('members.json');assert len(rows)==len(members)==2633
 observed=set()
 for m,r in zip(members,rows):
  raw=json.loads(Path(m['raw_record']).read_text());key=(raw['identity'],raw['cell_key']);assert key==(r['identity'],r['cell_key']) and key not in observed;observed.add(key)
  assert raw['target_gold_loaded']==False and raw['truncated']==r['truncated']
  if r['source']=='script_terminal_explicit_v1':
   e=r['evidence'][0];assert raw['raw_completion'].splitlines()[e['line_number']-1]==e['line'] and e['value']==r['prediction']
 missing=read('missing.json');assert len(missing)==55
 c_missing=json.loads((B/'partial_verification/missing-pairs.json').read_text());assert {(x['identity'],x['cell_key']) for x in missing}=={(x['identity'],x['cell_key']) for x in c_missing}
 table=[]
 for a in ['Native','LoopK2','C2','A','B','B-MN']:
  rr=[x for x in rows if x['cell_key']==a];parsed=sum(x['prediction'] is not None for x in rr);manual=sum(x['prediction'] is not None and x['source'].startswith('manual') for x in rr)
  table.append({'arm':a,'expected':448,'available':len(rr),'missing':448-len(rr),'parsed':parsed,'unresolved':len(rr)-parsed,'script_parsed':parsed-manual,'manual_recovered':manual,'parse_rate':parsed/len(rr),'truncated':sum(x['truncated'] for x in rr),'truncated_parsed':sum(x['truncated'] and x['prediction'] is not None for x in rr)})
 summary={'snapshot_pairs':2633,'expected_pairs':2688,'reused':768,'new':1865,'missing':55,'script_parsed':2492,'manual_reviewed':141,'manual_recovered':sum(t['manual_recovered'] for t in table),'parsed':sum(t['parsed'] for t in table),'unresolved':sum(t['unresolved'] for t in table),'gold_accessed_this_run':False,'scoring_performed':False,'rule':'明确最终选择v1; script_terminal_explicit_v1 + manual_difficult_case_v1','by_arm':table}
 assert summary['parsed']+summary['unresolved']==2633 and sum(t['missing'] for t in table)==55
 O.mkdir(parents=True,exist_ok=True)
 dump(H/'predictions_sealed.json',rows);dump(H/'summary.json',summary);dump(H/'verification.json',{'status':'verified','unique_pairs':2633,'direct_raw_reread':2633,'missing_matches_C':True,'script_evidence_matches_raw':2492,'manual_coverage':141,'manual_evidence_exact_substring':141,'gold_accessed':False,'scores_computed':False})
 with (O/'coverage_parse.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 lines=['# GPQA已有输出解析快照','', '口径：明确最终选择 v1；2026-11-03。状态：解析完成，待规划验收。', '',f"固定旧768+新1865=2633/2688条；缺55条独列。脚本自动解析2492条，仅人工复核其余141条难例（140条截断）；人工恢复{summary['manual_recovered']}条，最终已解析{summary['parsed']}条、未决{summary['unresolved']}条。解析不等于答对；本轮未读gold、未计分，不提供全448准确率。",'', '|组|预期|已有|缺失|脚本解析|人工恢复|已解析|未决|解析率（已有为分母）|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for t in table:lines.append('|'+ '|'.join(str(t[k]) for k in ['arm','expected','available','missing','script_parsed','manual_recovered','parsed','unresolved'])+f"|{t['parse_rate']:.2%}|")
 lines+=['','## 处理与边界','','文件成员先固定于members.json。按identity+cell_key合并，旧panel_index仅作来源，新index对448原题序；2633唯一pair已逐条回读，55缺失集合与C清单一致。选项直接取实际prepared_inputs.prompt，未读gold。', '', '脚本统一处理最后非空行可明确识别的完整答案，允许格式变体、裸字母和标签对应选项文本；有标签与文本冲突则交人工。截断前末答案完整也接受。人工只看脚本难判例，提供完整输出、候选和实际选项，遮蔽arm/identity/旧评分/gold；先看末尾和候选上下文，必要时全文。没有逐字人工审读2492条脚本成功例。', '', '人工保留明确完成承诺（含无撤回的末尾解释、重复终答或唯一选项文本映射）；未完成推理、已撤回答案或未解冲突保持null。逐条依据见review_a/b/c.json。未决不称基础设施无效，缺失不计入未决，也不填零充作完整成绩。', '', '旧128题历史结果已见，本轮不重新读gold且审阅视图遮蔽，并不等于全新从未见结果的盲评。完整448属于开发扩展；本报告是部分覆盖的事后解析。各组可用样本不同，解析率不能解释为能力或准确率差异。', '',f"证据目录：[{H.name}]({H})；[规则]({H/'RULES.md'})、[固定清单]({H/'members.json'})、[预测封存]({H/'predictions_sealed.json'})、[摘要]({H/'summary.json'})、[核验]({H/'verification.json'})。", '', '仅新增本次目录与报告；未改原raw/parser/sealed/报告，未操作补跑或云任务。']
 (O/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
