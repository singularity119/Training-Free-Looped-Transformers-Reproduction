import json,csv,hashlib,datetime,sys,collections,shutil
from pathlib import Path
b=Path(__file__).resolve().parent;root=b.parents[3];run=b.parent/'gpqa_retest_20261104/full/20261104T094719Z_r3'
sys.path.insert(0,str(b.parent/'mmlupro_two_parser_20261116'));from parsers import strict
read=lambda p:[json.loads(l) for l in p.open()]
groups=['Native','LoopK2','K2_fixed_t0_lambda0.9','C2','B']
tp=root/'资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json';tok=json.loads(tp.read_text());v={i:s for s,i in tok['model']['vocab'].items()};v.update({x['id']:x['content'] for x in tok['added_tokens']});special={x['id'] for x in tok['added_tokens'] if x.get('special')}
# Extra ID is absent from the old local vocabulary; exact surrounding raw-text readback shows empty decoded text. Token still counts toward caps.
extra=json.loads((b/'extra_token_readback.json').read_text())
for key,value in extra.items():v[int(key)]=value;special.add(int(key))
bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
for x in range(256):
 if x not in bs:bs.append(x);cs.append(256+n);n+=1
rev={chr(c):a for a,c in zip(bs,cs)}
def decode(ids):
 chunks=[];buf=bytearray()
 for i in ids:
  if i in special:chunks.append(buf.decode('utf-8',errors='replace'));buf.clear();chunks.append(v[i])
  else:buf.extend(rev[c] for c in v[i])
 chunks.append(buf.decode('utf-8',errors='replace'));return ''.join(chunks)
index=[x for x in read(run/'canonical_local_index.jsonl') if x['group_id'] in groups];assert len(index)==2240
panel={x['identity']:x for x in read(run/'terminal_readback/output/inputs/panel.jsonl')};pred=[];seen=set();cuts=collections.Counter()
for x in index:
 r=json.loads(Path(x['local_path']).read_text());assert r['identity']==x['identity'] and r['group_id']==x['group_id'];key=x['group_id'],x['identity'];assert key not in seen;seen.add(key)
 assert r['choices']==panel[x['identity']]['choices'];ids=r['generated_token_ids'];assert len(ids)==r['generated_token_count'];assert decode(ids)==r['generated_text_with_special_tokens'];assert r['max_new_tokens']==8192
 for cap in [2048,4096,8192]:
  cut=len(ids)>cap;t=decode(ids[:cap]) if cut else r['raw_completion'];p=strict(t,r['choices']);cuts[cap]+=cut
  last=t.rstrip().split('\n')[-1];q=last[15] if len(last)==17 and last[:15]=='Final answer: (' and last[-1]==')' else None
  if q not in r['choice_labels']:q=None
  assert p==q
  pred.append(dict(group_id=key[0],identity=key[1],cap=cap,prediction=p,actually_cut=cut,original_tokens=len(ids),raw_path=x['local_path'],last_line=last))
with (b/'sealed_predictions.jsonl').open('x') as f:
 for x in pred:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=len(pred),raw_records=len(index),gold_read=False,full_decode_matches=2240,cut_counts=cuts,rule='strict B: raw completion or token-prefix text, rstrip then exact terminal line; actual legal labels',source=str(run),post_hoc=True,sha256=hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest());(b/'prediction_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
# Reuse Gate G identity-aligned gold only after sealing.
gold={x['identity']:x['gold_letter'] for x in read(root/'资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl')};assert set(gold)==set(panel)
for x in pred:x['outcome']='U' if x['prediction'] is None else 'C' if x['prediction']==gold[x['identity']] else 'W'
summary=[]
for cap in [2048,4096,8192]:
 for g in groups:
  a=[x for x in pred if x['cap']==cap and x['group_id']==g];assert len(a)==448 and {x['identity'] for x in a}==set(panel)
  z=dict(cap=cap,group_id=g,N=448,**{k:sum(x['outcome']==k for x in a) for k in 'CWU'});z['ACC']=z['C']/448;summary.append(z)
o=root/'资产/报告/phase13/gpqa_B_budget_20261116';o.mkdir(exist_ok=False)
for name,rs in [('summary.csv',summary),('per_question.csv',pred)]:
 with (o/name).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
for z in summary:
 a=[x for x in csv.DictReader((o/'per_question.csv').open(encoding='utf-8-sig')) if int(x['cap'])==z['cap'] and x['group_id']==z['group_id']];c=sum(x['prediction']==gold[x['identity']] for x in a);u=sum(x['prediction']=='' for x in a);assert (c,len(a)-c-u,u)==(z['C'],z['W'],z['U'])
lines=['# GPQA五组：严格B口径token截断分析','','来源Phase13新prompt formal4 20261104T094719Z_r3，同一GPQA Main 448题，原生成上限8192。沿用最近MMLU-Pro截断分析的严格B口径。2048/4096仅截断已有生成token轨迹，未重跑模型。ACC=C/448，U保留分母；不是GPQA语义v1评分。','','|上限|配置|C|W|U|ACC|','|---|---|---:|---:|---:|---:|']
for z in summary:lines.append(f"|{z['cap']}|{z['group_id']}|{z['C']}|{z['W']}|{z['U']}|{z['ACC']*100:.3f}%|")
lines+=['','C2=K2 current-t λ=.5；B=K2联合头部滤波（配置B与严格解析B不同）。2240条完整token解码与原始保存文本完全一致；6720条三预算预测先封存再关联gold。独立字面末行检查和CSV计数复算通过。8192栏同样按严格B重新解析，不能与旧语义v1分数混用。']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n')
for name in ['run.py','prediction_seal.json','sealed_predictions.jsonl']:shutil.copy2(b/name,o/name)
print(json.dumps(summary,indent=2))
