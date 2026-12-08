import json,csv,hashlib,shutil
from pathlib import Path
b=Path(__file__).parent;old=b.parent/'mmlupro10_20261110/scoring_20261110';out=Path('../资产/报告/phase13/mmlupro_budget_20261110');out.mkdir(exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open()]
p=b/'sealed_predictions.jsonl';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((b/'prediction_seal.json').read_text())['sha256']
gold={x['identity']:chr(65+x['answer_index']) for x in read(old/'gold_join.jsonl')}
groups=['Native','LoopK2','K2_current_t_lambda0.9'];r=read(p)
r +=[{**x,'cap':8192} for x in read(old/'sealed_predictions.jsonl') if x['group_id'] in groups]
keys={(x['cap'],x['group_id'],x['identity']) for x in r};assert len(keys)==len(r)==10827
for x in r:x['outcome']='U' if x['prediction'] is None else 'C' if x['prediction']==gold[x['identity']] else 'W'
s=[]
for cap in [2048,4096,8192]:
 for g in groups:
  a=[x for x in r if x['cap']==cap and x['group_id']==g];assert len(a)==1203
  counts={k:sum(x['outcome']==k for x in a) for k in ['C','W','U']};s.append(dict(cap=cap,group=g,N=len(a),**counts,ACC=counts['C']/len(a)))
for name,rs in [('summary.csv',s),('per_question.csv',[{k:x[k] for k in ['cap','group_id','identity','prediction','outcome']} for x in r])]:
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
lines=['# MMLU-Pro 已有输出截断预算重评分','', '同一1203题，最终选择v1；ACC=C/1203，U计入分母。复用已有token ID，分别保留前2048、4096个生成token；8192是原始生成上限。未重新推理。','', '|预算|配置|C|W|U|ACC|','|---|---|---:|---:|---:|---:|']
for x in s:lines.append(f"|{x['cap']}|{x['group']}|{x['C']}|{x['W']}|{x['U']}|{100*x['ACC']:.2f}%|")
lines +=['','解码核验：3609条完整token序列均与保存的含特殊token文本完全一致。两档截断共7218条记录，其中627条实际截短并重新复核，6591条未改变并继承原封存判定。预测先封存，再关联gold。','', '复核范围：逐条筛查截断末尾上下文，对部分记录展开，并筛查较早明确承诺。此前已知完整输出总体成绩，因此属于事后截断分析，不是新的独立盲测。','', '本分析表示已有生成轨迹的前缀结果；没有测试较短预算下改写prompt、强制收尾或重新生成的效果。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
for n in ['sealed_predictions.jsonl','prediction_seal.json','preparation.json','reviews.jsonl']:shutil.copy2(b/n,out/n)
print(json.dumps(s,indent=2))
