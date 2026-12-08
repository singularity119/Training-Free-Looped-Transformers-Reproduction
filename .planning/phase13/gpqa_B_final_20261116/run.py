import json,csv,collections,datetime,hashlib,shutil,sys
from pathlib import Path
b=Path(__file__).resolve().parent;root=b.parents[3];run=b.parent/'gpqa_retest_20261104/full/20261104T094719Z_r3'
sys.path.insert(0,str(b.parent/'mmlupro_two_parser_20261116'));from parsers import strict
read=lambda p:[json.loads(l) for l in p.open()]
manifest=json.loads((run/'plan_manifest.json').read_text());groups=manifest['groups'];panel={x['identity']:x for x in read(run/'terminal_readback/output/inputs/panel.jsonl')};index=read(run/'canonical_local_index.jsonl');pred=[];seen=set();sets=collections.defaultdict(set)
for x in index:
 r=json.loads(Path(x['local_path']).read_text());key=x['group_id'],x['identity'];assert key not in seen;seen.add(key);sets[key[0]].add(key[1]);assert r['identity']==key[1] and r['group_id']==key[0] and r['choices']==panel[key[1]]['choices'] and r['choice_labels']==list('ABCD') and r['max_new_tokens']==8192
 t=r['raw_completion'];p=strict(t,r['choices']);last=t.rstrip().split('\n')[-1];q=last[15] if len(last)==17 and last[:15]=='Final answer: (' and last[-1]==')' else None
 if q is None or q not in 'ABCD':q=None
 assert p==q
 pred.append(dict(group_id=key[0],identity=key[1],prediction=p,truncated=r['truncated'],raw_path=x['local_path'],last_line=last))
assert len(pred)==8064 and len(sets)==18 and all(s==set(panel) and len(s)==448 for s in sets.values())
with (b/'sealed_predictions.jsonl').open('x') as f:
 for x in pred:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=8064,N=448,groups=18,gold_loaded=False,source=str(run),rule='raw_completion.rstrip(); last newline-delimited line; fullmatch Final answer: ([A-Z]) with literal parentheses and legal A-D; no other normalization or semantic fallback',independent_literal_checks=8064,sha256=hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest());(b/'prediction_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
gold={x['identity']:x['gold_letter'] for x in read(root/'资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl')};assert set(gold)==set(panel)
for x in pred:x['outcome']='U' if x['prediction'] is None else 'C' if x['prediction']==gold[x['identity']] else 'W'
summary=[]
for g in groups:
 a=[x for x in pred if x['group_id']==g['group_id']];z=dict(group_id=g['group_id'],k=g['k'],N=448,**{k:sum(x['outcome']==k for x in a) for k in 'CWU'});z['ACC']=z['C']/448;summary.append(z)
by={x['group_id']:x for x in summary}
for z in summary:z.update(delta_Native_pp=100*(z['C']-by['Native']['C'])/448,delta_same_K_Loop_pp=100*(z['C']-by['LoopK'+str(z['k'])]['C'])/448 if z['k'] else None)
o=root/'资产/报告/phase13/gpqa_B_final_20261116';o.mkdir(exist_ok=False)
for n,rs in [('final_overall.csv',summary),('final_per_question.csv',pred)]:
 with (o/n).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
export=list(csv.DictReader((o/'final_per_question.csv').open(encoding='utf-8-sig')));cc={}
for z in summary:
 a=[x for x in export if x['group_id']==z['group_id']];c=sum(x['prediction']==gold[x['identity']] for x in a);u=sum(x['prediction']=='' for x in a);assert (c,len(a)-c-u,u)==(z['C'],z['W'],z['U']);cc[z['group_id']]=c
for z in summary:
 assert z['delta_Native_pp']==100*(cc[z['group_id']]-cc['Native'])/448
 if z['k']:assert z['delta_same_K_Loop_pp']==100*(cc[z['group_id']]-cc['LoopK'+str(z['k'])])/448
prev=read(b.parent/'gpqa_B_budget_20261116/sealed_predictions.jsonl');lookup={(x['group_id'],x['identity']):x['prediction'] for x in pred};assert all(lookup[x['group_id'],x['identity']]==x['prediction'] for x in prev if x['cap']==8192)
lines=['# GPQA 18组8192上限最终测评结果','','用户于2026-11-16指定严格B口径作为这批GPQA最终结果。范围：Phase13新prompt formal4 20261104T094719Z_r3，Qwen3-4B-Instruct-2507，GPQA Main 448题×18组=8064条，原生成上限8192。此指定不重评或替代其他历史批次。','','仅对raw_completion执行rstrip()，取末行，re.fullmatch(r"Final answer: \\(([A-Z])\\)", last_line)，字母须属于实际A-D选项。大小写、标点、空格严格，无语义回退；truncated本身不否决完整末行。ACC=C/448，U保留分母。','','|配置|N|C|W|U|ACC|ΔNative pp|Δ同K Loop pp|','|---|---:|---:|---:|---:|---:|---:|---:|']
for x in summary:
 d='—' if x['delta_same_K_Loop_pp'] is None else f"{x['delta_same_K_Loop_pp']:+.3f}"
 lines.append(f"|{x['group_id']}|448|{x['C']}|{x['W']}|{x['U']}|{100*x['ACC']:.3f}%|{x['delta_Native_pp']:+.3f}|{d}|")
lines+=['','C2=K2 current-t λ=.5；F3=K3 fixed-t0 λ=.9；配置B=K2联合头部滤波，勿与解析口径B混淆。','','8064条覆盖/唯一身份/选项校验闭合，预测先封存再关联gold；独立字面末行校验、导出计数及基线差值复算通过，前次五组8192预测逐条一致。未重新推理，旧语义v1结果保留为历史参考；事后重解析，不是新独立盲实验。']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n');record=dict(status='USER_DESIGNATED_FINAL',date='2026-11-16',scope='Phase13 new-prompt formal4 20261104T094719Z_r3 GPQA18 8192',parser='strict_B',N=448,groups=18,rows=8064,report=str(o/'REPORT.md'),independent_verified=True,previous_five_groups_match=True)
(o/'FINAL_RESULT_SELECTION.json').write_text(json.dumps(record,indent=2)+'\n')
for n in ['run.py','sealed_predictions.jsonl','prediction_seal.json']:shutil.copy2(b/n,o/n)
print((o/'REPORT.md').read_text())
