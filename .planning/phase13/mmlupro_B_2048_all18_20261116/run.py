import json,csv,sys,hashlib,datetime,collections,shutil
from pathlib import Path
from decoder import decode
b=Path(__file__).resolve().parent;root=b.parents[3];parent=b.parent;src=parent/'mmlupro_two_parser_20261116';sys.path.insert(0,str(src));from parsers import strict
read=lambda p:[json.loads(l) for l in p.open()]
full=read(src/'sealed_predictions.jsonl');pred=[];cut=0
for x in full:
 r=json.loads(Path(x['raw_path']).read_text());ids=r['generated_token_ids'];assert len(ids)==r['generated_token_count'];assert decode(ids)==r['generated_text_with_special_tokens'];assert r['max_new_tokens']==8192 and r['choices']==x['choices']
 iscut=len(ids)>2048;cut+=iscut;t=decode(ids[:2048]) if iscut else r['raw_completion'];p=strict(t,r['choices']);last=t.rstrip().split('\n')[-1];q=last[15] if len(last)==17 and last[:15]=='Final answer: (' and last[-1]==')' else None
 if q not in r['choice_labels']:q=None
 assert p==q
 pred.append(dict(group_id=x['group_id'],identity=x['identity'],prediction=p,actually_cut=iscut,raw_path=x['raw_path'],last_line=last))
assert len(pred)==21654 and len({(x['group_id'],x['identity']) for x in pred})==21654
with (b/'sealed_predictions.jsonl').open('x') as f:
 for x in pred:f.write(json.dumps(x,ensure_ascii=False)+'\n')
(b/'prediction_seal.json').write_text(json.dumps(dict(rows=len(pred),actually_cut=cut,gold_read=False,sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest()),indent=2)+'\n')
gold={x['identity']:chr(65+x['answer_index']) for x in read(parent/'mmlupro10_20261110/scoring_20261110/gold_join.jsonl')};groups=json.loads((parent/'mmlupro10_20261110/formal1_20261110024825/package/plan_manifest.json').read_text())['groups'];summary=[]
for x in pred:x['outcome']='U' if x['prediction'] is None else 'C' if x['prediction']==gold[x['identity']] else 'W'
for g in groups:
 a=[x for x in pred if x['group_id']==g['group_id']];assert len(a)==1203 and {x['identity'] for x in a}==set(gold)
 z=dict(group_id=g['group_id'],k=g['k'],N=1203,**{k:sum(x['outcome']==k for x in a) for k in 'CWU'});z['ACC']=z['C']/1203;summary.append(z)
by={x['group_id']:x for x in summary}
for z in summary:z.update(delta_Native_pp=100*(z['C']-by['Native']['C'])/1203,delta_same_K_Loop_pp=100*(z['C']-by['LoopK'+str(z['k'])]['C'])/1203 if z['k'] else None)
o=root/'资产/报告/phase13/mmlupro_B_2048_all18_20261116';o.mkdir(exist_ok=False)
for n,rs in [('summary.csv',summary),('per_question.csv',pred)]:
 with (o/n).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
export=list(csv.DictReader((o/'per_question.csv').open(encoding='utf-8-sig')))
for z in summary:
 a=[x for x in export if x['group_id']==z['group_id']];c=sum(x['prediction']==gold[x['identity']] for x in a);u=sum(x['prediction']=='' for x in a);assert (c,len(a)-c-u,u)==(z['C'],z['W'],z['U'])
lookup={(x['group_id'],x['identity']):x['prediction'] for x in pred}
for x in read(parent/'mmlupro_B_budget_20261116/sealed_predictions.jsonl'):
 if x['cap']==2048:assert lookup[x['group_id'],x['identity']]==x['prediction']
lines=['# MMLU-Pro 18组2048截断：严格B口径','','同一10%抽样1203题×18组，截取已有8192上限生成轨迹的前2048个token，未重新推理。仅rstrip后末行精确Final answer: (X)，X在实际合法范围，无语义回退。ACC=C/1203，U保留分母。','','|配置|C|W|U|ACC|ΔNative pp|Δ同K Loop pp|','|---|---:|---:|---:|---:|---:|---:|']
for z in summary:
 d='—' if z['delta_same_K_Loop_pp'] is None else f"{z['delta_same_K_Loop_pp']:+.3f}"
 lines.append(f"|{z['group_id']}|{z['C']}|{z['W']}|{z['U']}|{z['ACC']*100:.3f}%|{z['delta_Native_pp']:+.3f}|{d}|")
lines+=['','全21654条token解码与保存全文一致；独立字面格式校验及CSV计数复算通过；前次三组2048预测逐条一致。预测先封存再关联gold。']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n')
for n in ['run.py','decoder.py','sealed_predictions.jsonl','prediction_seal.json']:shutil.copy2(b/n,o/n)
print((o/'REPORT.md').read_text())
