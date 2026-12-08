# -*- coding: utf-8 -*-
import json,random,csv,datetime
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';O=A/'报告/phase13/gpqa_full_score_20261103_full448';B=R/'.planning/phase13/gpqa_full/expand_20261103T024500Z';OLD=R/'.planning/phase13/gpqa_partial_parse/20261103_snapshot';COMMON=R/'.planning/phase13/gpqa_common_score/20261103_common_snapshot'
def read(p):return json.loads(p.read_text())
def jl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
sealed=read(H/'predictions_sealed.json');assert len(sealed)==2688 and (H/'parse_seal.json').exists();old=read(OLD/'predictions_sealed.json');assert sealed[:2633]==old
idx=jl(B/'final_verification/blind_extractions.jsonl');ix={(x['identity'],x['cell_key']):x for x in idx};panel=jl(B/'panel.jsonl');ids={x['identity'] for x in panel};assert len(ids)==448
goldpath=A/'报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl';gold=jl(goldpath);pool=read(A/'数据/phase13/gate_c/restored_20261102/instruct-pool.json')['rows'];assert len(gold)==len(pool)==448
rng=random.Random(20261008);gm={};pm={}
for i,(g,p) in enumerate(zip(gold,pool)):
 order=list(range(4));rng.shuffle(order);assert p['source_index']==i and p['identity']==g['identity'] and g['option_source_indices']==order and g['gold_letter']=='ABCD'[order.index(0)];assert p['choice_labels']==list('ABCD');gm[p['identity']]=g['gold_letter'];pm[p['identity']]=p
assert set(gm)==ids
for f in (B/'formal_r1/readback').glob('node-*/bootstrap/prepared_inputs.jsonl'):
 for p in jl(f):assert p['prompt']==pm[p['identity']]['prompt']
scored=[]
for x in sealed:
 key=x['identity'],x['cell_key'];m=ix[key];assert x['raw_record']==m['raw_record'];raw=read(Path(x['raw_record']));p=pm[x['identity']];assert (raw['identity'],raw['cell_key'])==key and raw['input_token_ids']==p['input_ids'];assert x['panel_index']==m['panel_index']==p['source_index']
 if x['source']=='script_terminal_explicit_v1':
  e=x['evidence'][0];assert raw['raw_completion'].splitlines()[e['line_number']-1]==e['line'] and e['value']==x['prediction']
 elif x.get('manual_evidence'):assert x['manual_evidence'] in raw['raw_completion']
 state='U' if x['prediction'] is None else 'C' if x['prediction']==gm[x['identity']] else 'W';scored.append({**x,'gold':gm[x['identity']],'outcome':state,'correct':state=='C'})
arms=['Native','LoopK2','C2','A','B','B-MN'];summary=[]
common=read(COMMON/'scored_rows.json');cb={(x['identity'],x['cell_key']):x for x in common};ci={x['identity'] for x in common};assert len(ci)==426
for x in scored:
 if (x['identity'],x['cell_key']) in cb:
  prev=cb[x['identity'],x['cell_key']];assert x['prediction']==prev['prediction'] and x['outcome']==prev['outcome']
for a in arms:
 z=[x for x in scored if x['cell_key']==a];assert len(z)==448 and {x['identity'] for x in z}==ids;c=Counter(x['outcome'] for x in z);extra=[x for x in z if x['identity'] not in ci];assert len(extra)==22;ec=Counter(x['outcome'] for x in extra);manual=[x for x in z if x['source'].startswith('manual') and x['prediction'] is not None]
 summary.append({'arm':a,'N':448,'C':c['C'],'W':c['W'],'U':c['U'],'ACC_percent':100*c['C']/448,'lower_percent':100*c['C']/448,'upper_percent':100*(c['C']+c['U'])/448,'common426_C':sum(x['correct'] for x in z if x['identity'] in ci),'added22_C':ec['C'],'added22_W':ec['W'],'added22_U':ec['U'],'manual_answer_count':len(manual),'manual_correct_count':sum(x['correct'] for x in manual),'automatic_only_C':c['C']-sum(x['correct'] for x in manual)})
lookup={(x['identity'],x['cell_key']):x for x in scored};paired=[]
for t,b in [('C2','LoopK2'),('A','LoopK2'),('A','C2'),('B','LoopK2'),('B','C2'),('B','B-MN')]:
 mat=Counter((lookup[i,t]['outcome'],lookup[i,b]['outcome']) for i in ids);gain=sum(lookup[i,t]['correct'] and not lookup[i,b]['correct'] for i in ids);loss=sum(not lookup[i,t]['correct'] and lookup[i,b]['correct'] for i in ids);paired.append({'treatment':t,'reference':b,'N':448,'gain_C_vs_WU':gain,'loss_WU_vs_C':loss,'delta_pp':100*(gain-loss)/448,'both_C':mat['C','C'],'both_not_C':448-gain-loss-mat['C','C'],'matrix_rows_treatment_columns_reference':{a:{b:mat[a,b] for b in 'CWU'} for a in 'CWU'}})
O.mkdir(exist_ok=True,parents=True)
for name,data in [('scored_rows.json',scored),('summary.json',summary),('paired.json',paired)]:save(H/name,data)
for name,data in [('accuracy.csv',summary),('paired.csv',[{k:v for k,v in p.items() if not isinstance(v,dict)} for p in paired])]:
 with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
verification={'time':datetime.datetime.now().astimezone().isoformat(),'unique_pairs':2688,'same_identities_per_arm':448,'old_predictions_exact_inherited':2633,'new_sealed_before_gold':55,'new_manual_reviewed':7,'old_corrections':0,'common426_prediction_and_score_unchanged':2556,'input_ids_match_pool':2688,'prompt_matches_existing_pool':True,'shuffle20261008_replayed_full448':True,'evidence_lines_checked':True,'gold_source':str(goldpath),'no_new_significance_family':True};save(H/'verification.json',verification)
lines=['# GPQA全448：统一明确最终选择评分','','2026-11-03；交付规划验收。唯一主口径：明确最终选择v1。固定448题×6组，2688条；沿用已验收2633预测，新增55预测先封存再关联gold，无旧预测更正。','','|组|N|正确C|错误W|未决U|ACC=C/N|未决上下界|','|---|---:|---:|---:|---:|---:|---:|']
for x in summary:lines.append(f"|{x['arm']}|448|{x['C']}|{x['W']}|{x['U']}|{x['ACC_percent']:.2f}%|[{x['lower_percent']:.2f}%, {x['upper_percent']:.2f}%]|")
notion='\n'.join(lines[4:])+ '\n\n口径：明确最终选择v1；GPQA Main全448开发扩展；U保留分母，界限不是置信区间。\n';(O/'Notion可用表.md').write_text(notion)
lines+=['','U不是确定答错或基础设施无效；主ACC按未判对保留分母。上下界不是置信区间。','','## 配对描述','','gain=前组C、后组W/U；loss=前组W/U、后组C；不是时间上的改答。','','|前组−后组|gain|loss|净题数|差值pp|','|---|---:|---:|---:|---:|']
for p in paired:lines.append(f"|{p['treatment']}−{p['reference']}|{p['gain_C_vs_WU']}|{p['loss_WU_vs_C']}|{p['gain_C_vs_WU']-p['loss_WU_vs_C']:+d}|{p['delta_pp']:+.2f}|")
for p in paired:
 lines+=['',f"### {p['treatment']}（行）对{p['reference']}（列）",'', '|状态|C|W|U|','|---|---:|---:|---:|']
 for state,values in p['matrix_rows_treatment_columns_reference'].items():lines.append('|'+state+'|'+'|'.join(str(values[c]) for c in 'CWU')+'|')
lines+=['','## 从共同426题到全448题','','共同426的2556个预测与评分全部不变。此次增加22个题目×6=132对，其中77对原已在2633快照，55对本次补齐。不能把新增132对都称为新生成。','','|组|共同426正确|新增22题C/W/U|全448正确|','|---|---:|---|---:|']
for x in summary:lines.append(f"|{x['arm']}|{x['common426_C']}|{x['added22_C']}/{x['added22_W']}/{x['added22_U']}|{x['C']}|")
lines+=['','## 解析与核验范围','','新增55：48脚本自动、7难例人工审阅，恢复4条、3条未决。人工视图仅选项/全文/候选/截断标志，遮蔽arm、identity与gold；最后完整承诺后附注/排版未撤回者接受，末尾仍比较或条件推理者保留U。脚本自动例不逐字人工重审。旧2633含2492脚本解析、23人工恢复及118未决，原样继承，合并后2567已解析、121未决。历史结果/gold已见，不称全新盲实验。','', '已定向核验2688唯一身份、六组同448、原2633完整预测对象继承、raw路径/输入token、实际prompt、答案证据及原shuffle20261008全448回放。gold沿已有D11侧车，未重新下载或独立复读原始CSV；原采集input/runtime/cache/diagnostics核验按规划PASS复用。','', '人工判定影响（剔除人工答案仍保持N448，作为来源透明度辅助，不改变唯一主口径）：','','|组|人工给出答案条数|其中正确|排除人工答案后的正确数/448|','|---|---:|---:|---:|']
for x in summary:lines.append(f"|{x['arm']}|{x['manual_answer_count']}|{x['manual_correct_count']}|{x['automatic_only_C']}/448|")
lines+=['','全448是开发扩展，含复用768＋formal1865＋repair55，非独立验证。新增采集成本60.02 A100 GPUh（含失败首次尝试），本评分仅CPU。模型revision仍UNVERIFIED_OSS_COPY。旧2633、共同426及首轮128报告不改，不将全448替换进原15项统计，不新增p值/显著性family。Notion仅交付可用表，由规划验收后更新。','',f'证据：[目录]({H})；[预测封存]({H/"predictions_sealed.json"})；[7条人工依据]({H/"manual_reviews.json"})；[逐题评分]({H/"scored_rows.json"})；[核验]({H/"verification.json"})；[Notion可用表]({O/"Notion可用表.md"})。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'summary':summary,'paired':paired},ensure_ascii=False,indent=2))
