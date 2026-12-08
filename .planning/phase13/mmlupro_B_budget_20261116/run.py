import json,csv,hashlib,datetime,sys
from pathlib import Path
b=Path(__file__).parent;parent=b.parent;cut=parent/'mmlupro_budget_20261110';full=parent/'mmlupro_two_parser_20261116';sys.path.insert(0,str(full));from parsers import strict
read=lambda p:[json.loads(l) for l in p.open()]
f={(x['group_id'],x['identity']):x for x in read(full/'sealed_predictions.jsonl')};texts={x['review_id']:x for x in read(cut/'blind.jsonl')};m=read(cut/'mapping.private.jsonl');pred=[]
for x in m:
 z=f[x['group_id'],x['identity']]
 assert x['raw_path']==z['raw_path']
 if x['actually_cut']:
  t=texts[x['review_id']];assert t['choices']==z['choices'];p=strict(t['completion'],t['choices']);method='saved_token_prefix_strict_B'
 else:p=z['B'];method='unchanged_completion_inherits_sealed_B'
 pred.append({**x,'prediction':p,'method':method})
assert len(pred)==7218 and len({(x['group_id'],x['identity'],x['cap']) for x in pred})==7218
with (b/'sealed_predictions.jsonl').open('x') as h:
 for x in pred:h.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=7218,cut=627,unchanged=6591,gold_loaded=False,sha256=hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest(),rule=str(full/'parsers.py'),cut_text_source=str(cut/'blind.jsonl'),post_hoc=True)
(b/'prediction_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
# Gold is loaded only after both cutoff predictions are sealed.
gold={x['identity']:chr(65+x['answer_index']) for x in read(parent/'mmlupro10_20261110/scoring_20261110/gold_join.jsonl')};groups=['Native','LoopK2','K2_current_t_lambda0.9']
for (g,i),x in f.items():
 if g in groups:pred.append(dict(group_id=g,identity=i,cap=8192,prediction=x['B']))
for x in pred:x['outcome']='U' if x['prediction'] is None else 'C' if x['prediction']==gold[x['identity']] else 'W'
rows=[]
for cap in [2048,4096,8192]:
 for g in groups:
  a=[x for x in pred if x['cap']==cap and x['group_id']==g];assert len(a)==1203
  z=dict(cap=cap,group_id=g,N=1203,**{k:sum(x['outcome']==k for x in a) for k in 'CWU'});z['ACC']=z['C']/1203;rows.append(z)
o=Path('/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/mmlupro_B_budget_20261116');o.mkdir(exist_ok=False)
for n,rs in [('summary.csv',rows),('per_question.csv',[{k:x[k] for k in ['cap','group_id','identity','prediction','outcome']} for x in pred])]:
 with (o/n).open('w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
# Independently count from exported per-question records, using gold directly.
export=list(csv.DictReader((o/'per_question.csv').open(encoding='utf-8-sig')))
for z in rows:
 a=[x for x in export if int(x['cap'])==z['cap'] and x['group_id']==z['group_id']];c=sum(x['prediction']==gold[x['identity']] for x in a);u=sum(x['prediction']=='' for x in a);assert (c,len(a)-c-u,u)==(z['C'],z['W'],z['U'])
lines=['# 严格B口径：已有输出token截断重评分','','范围沿用此前三组：Native、LoopK2、K2 current-t λ=.9，同一1203题。按保存的生成token前缀截至2048、4096；8192为原生成上限。B仅rstrip尾空白后精确匹配末行Final answer: (X)，检查合法选项，不作语义回退。ACC=C/1203，U保留分母。','','|上限|配置|C|W|U|ACC|','|---|---|---:|---:|---:|---:|']
for z in rows:lines.append(f"|{z['cap']}|{z['group_id']}|{z['C']}|{z['W']}|{z['U']}|{z['ACC']*100:.3f}%|")
lines+=['','复用先前已核验token解码的627条截断文本；6591条未改变输出继承封存B预测。两档预测先封存再关联gold，导出逐题结果独立复算计数一致。属于事后轨迹截断分析，未重新推理，不替代已指定的8192最终测评结果。']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n')
import shutil
for n in ['run.py','sealed_predictions.jsonl','prediction_seal.json']:shutil.copy2(b/n,o/n)
print(json.dumps(rows,indent=2))
