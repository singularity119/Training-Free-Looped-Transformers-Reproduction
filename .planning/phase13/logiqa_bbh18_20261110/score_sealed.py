"""Join gold only after complete sealing; descriptive fixed-denominator scoring."""
import json,csv,collections,datetime
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[3];V=B/'verification';O=R/'资产/报告/phase13/logiqa_bbh18_20261110'
seal=json.loads((V/'seal.json').read_text());assert seal['rows']==9216 and seal['gold_read'] is False
rows=[json.loads(l) for l in (O/'predictions_sealed.jsonl').open()];assert len(rows)==9216
gold_start=datetime.datetime.now(datetime.timezone.utc).isoformat()
gold=json.loads((R/'资产/报告/phase13/gate_d_20261103T0215/gold_mapping.json').read_text())['mapping'];gm={x['identity']:x['target'].strip('()') for x in gold}
for x in rows:
 x['gold']=gm[x['identity']];x['outcome']='U' if x['prediction'] is None else ('C' if x['prediction']==x['gold'] else 'W')
assert len({x['identity'] for x in rows})==512
manifest=json.loads((B/'formal1_20261110150825/package/plan_manifest.json').read_text());groups=manifest['groups'];tasks=['logical_deduction_five_objects','tracking_shuffled_objects_five_objects','boolean_expressions','date_understanding']
scopes={'LogiQA':['logiqa2'],'BBH_macro':tasks}|{t:[t] for t in tasks};table=[];paired=[]
for scope,ts in scopes.items():
 sub=[x for x in rows if x['task'] in ts];by={(x['group_id'],x['identity']):x for x in sub}
 for g in groups:
  arm=g['group_id'];a=[x for x in sub if x['group_id']==arm];c=collections.Counter(x['outcome'] for x in a);n=len(a);assert n==(256 if len(ts)>1 or scope=='LogiQA' else 64)
  ref='LoopK3' if g['k']==3 else 'LoopK2' if g['k']==2 else 'Native'
  v=dict(scope=scope,configuration=arm,N=n,C=c['C'],W=c['W'],U=c['U'],ACC_pct=100*c['C']/n,upper_pct=100*(c['C']+c['U'])/n,sameK_reference=ref)
  for label,r in [('Native','Native'),('sameK',ref)]:
   gain=sum(x['outcome']=='C' and by[r,x['identity']]['outcome']!='C' for x in a);loss=sum(x['outcome']!='C' and by[r,x['identity']]['outcome']=='C' for x in a)
   v['delta_'+label+'_pp']=100*(gain-loss)/n;paired.append(dict(scope=scope,target=arm,reference=r,N=n,gain=gain,loss=loss,delta_pp=100*(gain-loss)/n))
  table.append(v)
def csvout(name,data):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
csvout('summary.csv',table);csvout('paired.csv',paired)
csvout('per_question.csv',[{k:x[k] for k in ['id','identity','task','group_id','raw_path','prediction','gold','outcome','truncated']} for x in rows])
(V/'gold_join.json').write_text(json.dumps(dict(started_at=gold_start,sealed_at=seal['sealed_at'],matched_unique=512,matched_pairs=9216),indent=2))
lines=['# Gate J：LogiQA / BBH 全18配置重测','', '覆盖9216/9216唯一组合；各配置LogiQA256、BBH四任务各64。原始有效输出3308 + repair2 3072 + repair5 2836，运行间无重复。','', 'Qwen3-4B-Instruct-2507旧OSS模型，来源UNVERIFIED_OSS_COPY；BF16、greedy、8192、batch1、冻结prompt与token IDs。先16卡双机，最后补缺8卡单机；每GPU六个独立worker。','', '最终选择v1：最后完整明确且未撤回的承诺；实际选项映射；截断不单独决定U。全量程序扫描，9030自动接受、186匿名终段语义复核（147种不同文本），不是逐字人工通读全部输出。全部预测封存后才加载gold。','', f"截断{seal['truncated']}条；U共{seal['unresolved']}条。主ACC=C/N，U保留分母；upper=(C+U)/N只是未决界限，不是置信区间。BBH四任务等权macro在本固定等量面板上等于micro。不同基准不合并，不新增显著性检验。",'']
for scope in scopes:
 lines += ['## '+scope,'','|配置|C|W|U|N|ACC%|ΔNative pp|同K参照|Δ同K pp|','|---|---:|---:|---:|---:|---:|---:|---|---:|']
 for x in table:
  if x['scope']==scope:lines.append(f"|{x['configuration']}|{x['C']}|{x['W']}|{x['U']}|{x['N']}|{x['ACC_pct']:.4f}|{x['delta_Native_pp']:+.4f}|{x['sameK_reference']}|{x['delta_sameK_pp']:+.4f}|")
 lines.append('')
lines+=['配对gain/loss见paired.csv；逐题结果见per_question.csv；预测封存文件predictions_sealed.jsonl；验收证据位于tflt/.planning/phase13/logiqa_bbh18_20261110/verification。','', '此为执行结果，规划Gate验收待处理。']
(O/'REPORT.md').write_text('\n'.join(lines))
print(json.dumps([x for x in table if x['scope'] in ['LogiQA','BBH_macro']],ensure_ascii=False))
