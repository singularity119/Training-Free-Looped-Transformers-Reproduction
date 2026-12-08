import json,random,csv
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';O=A/'报告/phase13/gpqa_common_score_20261103_common_snapshot';S=R/'.planning/phase13/gpqa_partial_parse/20261103_snapshot'
def read(p):return json.loads(p.read_text())
def jl(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 members=read(H/'members.json');ids={r['identity'] for r in members};N=len(ids);assert N==426
 goldpath=A/'报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl';gold=jl(goldpath)
 pool=read(A/'数据/phase13/gate_c/restored_20261102/instruct-pool.json')['rows'];assert len(gold)==len(pool)==448
 rng=random.Random(20261008);gm={};pm={}
 for i,(g,p) in enumerate(zip(gold,pool)):
  order=list(range(4));rng.shuffle(order)
  assert p['source_index']==i and p['identity']==g['identity'] and g['option_source_indices']==order and g['gold_letter']=='ABCD'[order.index(0)]
  gm[g['identity']]=g['gold_letter'];pm[p['identity']]=p
 rows=[r for r in read(S/'predictions_sealed.json') if r['identity'] in ids];assert len(rows)==N*6
 scored=[]
 for r in rows:
  raw=read(Path(r['raw_record']));p=pm[r['identity']]
  assert raw['identity']==r['identity'] and raw['cell_key']==r['cell_key'] and raw['input_token_ids']==p['input_ids']
  assert p['choice_labels']==list('ABCD')
  state='U' if r['prediction'] is None else ('C' if r['prediction']==gm[r['identity']] else 'W')
  scored.append({**r,'gold':gm[r['identity']],'outcome':state,'correct':state=='C'})
 arms=['Native','LoopK2','C2','A','B','B-MN'];table=[]
 for arm in arms:
  rr=[r for r in scored if r['cell_key']==arm];ct=Counter(r['outcome'] for r in rr);assert len(rr)==N and {r['identity'] for r in rr}==ids
  table.append({'arm':arm,'N':N,'C':ct['C'],'W':ct['W'],'U':ct['U'],'ACC_percent':100*ct['C']/N,'unresolved_lower_percent':100*ct['C']/N,'unresolved_upper_percent':100*(ct['C']+ct['U'])/N})
 lookup={(r['identity'],r['cell_key']):r for r in scored};pairs=[]
 for t,b in [('C2','LoopK2'),('A','LoopK2'),('A','C2'),('B','LoopK2'),('B','C2'),('B','B-MN')]:
  matrix=Counter((lookup[i,t]['outcome'],lookup[i,b]['outcome']) for i in ids)
  gain=sum(lookup[i,t]['correct'] and not lookup[i,b]['correct'] for i in ids);loss=sum(not lookup[i,t]['correct'] and lookup[i,b]['correct'] for i in ids)
  pairs.append({'treatment':t,'reference':b,'N':N,'delta_pp':100*(gain-loss)/N,'gain_correct_vs_notcorrect':gain,'loss_notcorrect_vs_correct':loss,'both_correct':matrix['C','C'],'both_notcorrect':N-gain-loss-matrix['C','C'],'outcome_matrix_treatment_rows_reference_columns':{x:{y:matrix[x,y] for y in 'CWU'} for x in 'CWU'}})
 O.mkdir(parents=True,exist_ok=True);dump(H/'scored_rows.json',scored);dump(H/'summary.json',table);dump(H/'paired.json',pairs)
 dump(H/'verification.json',{'unique_common_identities':N,'incomplete_identities':22,'pairs':N*6,'gold_source':str(goldpath),'gold_shuffle_replay_all448':True,'raw_input_ids_match_pool':N*6,'selection_before_gold':True,'predictions_unchanged':True,'no_new_significance_tests':True})
 for name,data in [('accuracy.csv',table),('paired.csv',[{k:v for k,v in x.items() if not isinstance(v,dict)} for x in pairs])]:
  with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 lines=['# GPQA六组共同完整题集ACC','', '2026-11-03；已评分，待规划验收。口径：已验收明确最终选择v1封存预测。', '', '先按六组均有有效raw冻结共同426题（2556条），未按可解析或正确筛题。448题中22题至少一组缺输出而不在共同集合；55个缺失pair集中在这些22题。旧768+新1865的2633条快照中，另77条属于未齐题的已有输出，未混入同N比较。', '', '|组|N|正确C|错误W|未决U|ACC=C/N|未决上下界|','|---|---:|---:|---:|---:|---:|---:|']
 for t in table:lines.append(f"|{t['arm']}|{N}|{t['C']}|{t['W']}|{t['U']}|{t['ACC_percent']:.2f}%|[{t['unresolved_lower_percent']:.2f}%, {t['unresolved_upper_percent']:.2f}%]|")
 lines+=['','未决保留分母，主点估计按未判对处理。上下界仅反映未决可能正确与否，不是置信区间。','','## 配对描述','','gain为前组正确、后组未判对（W或U）；loss相反。保留完整C/W/U的3×3翻转表于paired.json，不把未决冒称确定错误。', '', '|前组−后组|差值pp|gain|loss|均正确|均未判对|','|---|---:|---:|---:|---:|---:|']
 for p in pairs:lines.append(f"|{p['treatment']}−{p['reference']}|{p['delta_pp']:+.2f}|{p['gain_correct_vs_notcorrect']}|{p['loss_notcorrect_vs_correct']}|{p['both_correct']}|{p['both_notcorrect']}|")
 lines+=['','## 可比性与核验','','这是由运行完成情况形成的部分共同面板，可能存在完成选择偏差，不能称全448结果或独立验证。不与旧128直接比较归因。只报描述性ACC/差值和配对翻转，不新增p值或多重检验family。', '', '成员在读gold前落盘；沿已验收预测，无重新解析或改答案。只读D11配套448 gold，按原全量顺序重放shuffle20261008并核对option_source_indices/gold_letter；2556条实际raw的input_token_ids与配套pool逐条相等。身份、同N和C/W/U闭合已核验。未重新下载或独立重读原始CSV，gold来源为既有D11冻结文件。', '', f"[成员]({H/'members.json'}) · [未齐题]({H/'excluded_incomplete.json'}) · [逐题评分]({H/'scored_rows.json'}) · [核验]({H/'verification.json'}) · [配对明细]({H/'paired.json'})", '', '仅新增fresh评分证据及报告，不改旧raw/parser/封存/报告，不操作云任务或影响C补跑。']
 (O/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'table':table,'pairs':pairs},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
