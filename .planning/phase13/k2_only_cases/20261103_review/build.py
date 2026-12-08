# -*- coding: utf-8 -*-
from pathlib import Path
import json,csv,html
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';O=A/'报告/phase13/k2_only_cases_20261103_review';O.mkdir(parents=True,exist_ok=True)
rows=json.loads((R/'.planning/phase13/gpqa_historical_comparison/20261103_common426/current_rows.json').read_text());by={(r['identity'],r['cell_key']):r for r in rows};pool={r['identity']:r for r in json.loads((A/'数据/phase13/gate_c/restored_20261102/instruct-pool.json').read_text())['rows']};ids=sorted({r['identity'] for r in rows},key=lambda i:pool[i]['source_index'])
sets={v:{i for i in ids if by[i,'LoopK2'][key] and not by[i,'C2'][key]} for v,key in [('S2','s2_correct'),('final','correct')]};out=[]
for i in ids:
 if i not in sets['S2']|sets['final']:continue
 p=pool[i];k=by[i,'LoopK2'];c=by[i,'C2'];kk=json.loads(Path(k['raw_record']).read_text());cc=json.loads(Path(c['raw_record']).read_text())
 item={'source_index':p['source_index'],'identity':i,'in_S2':i in sets['S2'],'in_final':i in sets['final'],'question':p['question'],'options':dict(zip(p['choice_labels'],p['choices'])),'gold':c['gold']}
 for label,r,raw in [('K2',k,kk),('C2',c,cc)]:
  item[label]={'S2_prediction':r['s2_prediction'],'final_prediction':r['prediction'],'S2_correct':r['s2_correct'],'final_correct':r['correct'],'truncated':r['truncated'],'S2_mode':r['s2_mode'],'final_source':r['source'],'raw_path':r['raw_record'],'tail':raw['raw_completion'][-2200:],'full_output':raw['raw_completion']}
 out.append(item)
summary={'common_N':426,'S2_K2_only':len(sets['S2']),'final_K2_only':len(sets['final']),'intersection':len(sets['S2']&sets['final']),'union':len(out),'S2_only_indices':[x['source_index'] for x in out if x['in_S2'] and not x['in_final']],'final_only_indices':[x['source_index'] for x in out if x['in_final'] and not x['in_S2']]}
for name,s in sets.items():
 key='S2_prediction' if name=='S2' else 'final_prediction';rr=[x for x in out if x['identity'] in s];summary[name+'_C2_wrong']=sum(x['C2'][key] is not None for x in rr);summary[name+'_C2_unresolved']=sum(x['C2'][key] is None for x in rr);summary[name+'_C2_truncated']=sum(x['C2']['truncated'] for x in rr)
(O/'cases.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');(H/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
flat=[{'source_index':x['source_index'],'identity':x['identity'],'in_S2':x['in_S2'],'in_final':x['in_final'],'gold':x['gold'],**{f'{a}_{key}':x[a][key] for a in ['K2','C2'] for key in ['S2_prediction','final_prediction','truncated','raw_path']}} for x in out]
with (O/'index.csv').open('w',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
e=html.escape
cards=[]
for x in out:
 flags=('S2 ' if x['in_S2'] else '')+('最终选择' if x['in_final'] else '')
 opts=''.join(f'<li><b>{a}</b>. {e(t)}'+(' <strong>← GT</strong>' if a==x['gold'] else '')+'</li>' for a,t in x['options'].items())
 cols=[]
 for arm in ['K2','C2']:
  r=x[arm];pred=lambda v:v if v is not None else '未决'
  cols.append(f'<div><h3>{arm}</h3><p>旧S2：{pred(r["S2_prediction"])} · 最终选择：{pred(r["final_prediction"])} · 截断：{r["truncated"]}</p><h4>输出末尾（最多2200字符）</h4><pre>{e(r["tail"])}</pre><details><summary>展开完整生成输出</summary><pre>{e(r["full_output"])}</pre></details><details><summary>原始文件路径与解析来源</summary><p>{e(r["raw_path"])}</p><p>{e(r["S2_mode"])} / {e(r["final_source"])}</p></details></div>')
 cards.append(f'<article id="q{x["source_index"]}" data-s2="{int(x["in_S2"])}" data-final="{int(x["in_final"])}"><h2>源行 {x["source_index"]} <small>{flags}</small></h2><p>{e(x["question"])}</p><ul>{opts}</ul><div class="cols">'+''.join(cols)+'</div></article>')
page='''<!doctype html><meta charset="utf-8"><title>K2对、C2未判对逐题复核</title><style>body{font-family:system-ui;margin:28px;background:#f4f6fa;color:#172033}header{position:sticky;top:0;background:#fff;padding:16px;border-bottom:2px solid #ccc}article{background:white;padding:24px;margin:22px 0;border-radius:12px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 ui-monospace}small{font-size:14px;color:#456}button,input{padding:8px;margin:4px}details{padding:10px;background:#f5f7fa;margin:10px 0}li{margin:8px 0}@media(max-width:850px){.cols{grid-template-columns:1fr}}</style><header><b>K2对、C2未判对：共同426题</b><p>固定已验收预测；未重新解析或评分。“未判对”包含错误和未决。源行从0开始。以下仅展示单方向差异，不能据此代替完整方法比较。</p>'''+f'<p>S2 {summary["S2_K2_only"]}题；最终选择 {summary["final_K2_only"]}题；重叠{summary["intersection"]}题；合并{len(out)}题。</p>'+'''<button onclick="filter('all')">全部</button><button onclick="filter('s2')">旧S2</button><button onclick="filter('final')">最终选择</button><input id="q" placeholder="输入源行定位"><button onclick="location.hash='q'+document.getElementById('q').value">定位</button><span id="count"></span></header>'''+''.join(cards)+'''<script>function filter(mode){let n=0;document.querySelectorAll('article').forEach(a=>{let show=mode==='all'||a.dataset[mode]==='1';a.style.display=show?'':'none';n+=show});document.getElementById('count').textContent='显示 '+n+' 题'}filter('all')</script>'''
(O/'逐题复核.html').write_text(page)
md=['# K2对、C2未判对：两个评分口径的逐题清单','','固定当前共同426题，沿已验收预测，不重解析。源行编号为原GPQA CSV的0-based source_index。','',f'- 旧S2：{summary["S2_K2_only"]}题，其中C2明确错误{summary["S2_C2_wrong"]}、未提取/冲突{summary["S2_C2_unresolved"]}。',f'- 最终选择：{summary["final_K2_only"]}题，其中C2明确错误{summary["final_C2_wrong"]}、未决{summary["final_C2_unresolved"]}。',f'- 两口径重叠{summary["intersection"]}题，合并{len(out)}题。',f'- 仅旧S2源行：{summary["S2_only_indices"]}；仅最终选择源行：{summary["final_only_indices"]}。','',f'[打开逐题复核页面]({O/"逐题复核.html"})：每题含题干、实际选项、GT、两组两套预测、截断标志、并排末尾及可展开全文。',f'[CSV索引]({O/"index.csv"}) · [完整JSON]({O/"cases.json"})','','这是按用户指定方向筛选的案例集，不是额外样本总体或新的方法评估。未决不等于确定答错。本页使用已有gold，仅展示答案与输出，不由阅读推理反向修改预测。']
(O/'REPORT.md').write_text('\n'.join(md)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2))
