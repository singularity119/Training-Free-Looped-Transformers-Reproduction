import json,ast,re,csv,statistics
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';D=A/'数据/phase13/hpc_gpqa_history/20261103_d4_restored/phase11_d4_gpqa_main';O=A/'报告/phase13/d4_current_comparison_20261103_remote';O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def jl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def extractor(root):
 s=ast.parse((root/'src/tflt/loopscope/phase11_s2.py').read_text());f=next(n for n in s.body if isinstance(n,ast.FunctionDef) and n.name=='extract_s2');p=ast.parse((root/'src/tflt/loopscope/phase11_posthoc.py').read_text());v=next(n.value for n in p.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='S1_PATTERN' for t in n.targets));ns={'re':re,'S1_PATTERN':ast.literal_eval(v)};exec(compile(ast.Module(body=[f],type_ignores=[]),'<frozen source>','exec'),ns);return ns['extract_s2'],ast.dump(f),ns['S1_PATTERN']
m=read(D/'manifest.json');bad=[x['local'] for x in m['files'] if not (D/x['local']).is_file() or (D/x['local']).stat().st_size!=x['bytes']];assert not bad
oldsrc=D/'staging/phase11-gate-d4-final-s2-20261013T092046Z/source';ex,a,p=extractor(oldsrc);nowex,b,q=extractor(R);assert a==b and p==q
pool={x['identity']:x for x in read(D/'inputs/phase11-gate-a-20261008T094044Z/gpqa_main-prepared/gpqa_main-pool.json')['rows']};gold={x['identity']:x for x in jl(D/'inputs/phase11-gate-a-20261008T094044Z/gpqa_main-prepared/sealed/gpqa_main-gold.jsonl')};npool={x['identity']:x for x in read(A/'数据/phase13/gate_c/restored_20261102/instruct-pool.json')['rows']};preds=jl(D/'artifacts/phase11-gate-d4-final-20261013T141800Z/analysis/predictions.jsonl');pred={(x['cell_id'],x['identity']):x for x in preds};assert len(pred)==8064
raw={};coverage=[];envs={};cmds={};paths={}
for c in m['cells']:
 records=[]
 for rr in c['raw_roots']:
  run=D/Path(rr['run_root']).relative_to(m['remote_root']);cmd=read(run/'command_args.json');env=read(run/'env.json');assert cmd['cell']['cell_id']==c['cell'];envs[str(run)]=env;cmds[str(run)]=cmd
  for line,x in enumerate(jl(run/'records.jsonl'),1):
   key=(c['cell'],x['identity']);assert key not in raw;assert x['identity'] in pool;assert x['canonical_index']==pool[x['identity']]['source_index'];assert len(x['generated_token_ids'])==x['generated_token_count'];assert ex(x['generated_text'])==pred[key]['S2'];raw[key]=x;paths[key]=(str(run/'records.jsonl'),line);records.append(x)
 assert len(records)==len({x['identity'] for x in records})==448
 cc=sum(pred[c['cell'],x['identity']]['S2']['predicted_label']==gold[x['identity']]['gold_letter'] for x in records)
 coverage.append({'cell':c['cell'],'N':448,'C':cc,'U':sum(pred[c['cell'],x['identity']]['S2']['predicted_label'] is None for x in records),'ends':dict(Counter(x['end_reason'] for x in records))})
assert len(raw)==8064
current=read(R/'.planning/phase13/gpqa_historical_comparison/20261103_common426/current_rows.json');mapping={'LoopK2':'gpqa_main-q4-w15-18-k2-loop','C2':'gpqa_main-q4-w15-18-k2-online-current-t-lambda0.5'};rows=[]
for x in current:
 i=x['identity'];arm=x['cell_key'];key=mapping[arm],i;o=raw[key];n=read(Path(x['raw_record']));op=pred[key]['S2']['predicted_label'];oc=op==gold[i]['gold_letter'];assert gold[i]['gold_letter']==x['gold'];assert pool[i]['choices']==npool[i]['choices'];assert pool[i]['prompt']==npool[i]['prompt'];assert pool[i]['input_ids']==n['input_token_ids'];assert npool[i]['input_ids']==n['input_token_ids'];assert ex(n['raw_completion'])['predicted_label']==x['s2_prediction']
 ot=o['generated_token_ids'];nt=n['generated_token_ids'];eq=ot==nt;first=next((j for j,(u,v) in enumerate(zip(ot,nt)) if u!=v),min(len(ot),len(nt))) if not eq else None
 direction='gain' if not oc and x['s2_correct'] else 'loss' if oc and not x['s2_correct'] else 'both_correct' if oc else 'both_not_correct'
 rows.append({'identity':i,'panel_index':x['panel_index'],'arm':arm,'gold':x['gold'],'old_S2':op,'current_S2':x['s2_prediction'],'old_correct':oc,'current_correct':x['s2_correct'],'direction':direction,'input_equal':True,'options_equal':True,'prompt_equal':True,'tokens_equal':eq,'text_equal':o['generated_text']==n['raw_completion'],'old_length':len(ot),'current_length':len(nt),'first_token_divergence_0based':first,'old_token_at_divergence':ot[first] if first is not None and first<len(ot) else None,'current_token_at_divergence':nt[first] if first is not None and first<len(nt) else None,'old_end':o['end_reason'],'current_end':n['end_reason'],'old_raw':paths[key][0],'old_raw_line':paths[key][1],'current_raw':x['raw_record'],'old_S2_mode':pred[key]['S2']['answer_mode'],'current_S2_mode':ex(n['raw_completion'])['answer_mode']})
summary=[]
for arm,cell in mapping.items():
 rr=[x for x in rows if x['arm']==arm];ids={x['identity'] for x in rr};full=next(x for x in coverage if x['cell']==cell);removed=[x for (c,i),x in raw.items() if c==cell and i not in ids];dif=[x['first_token_divergence_0based'] for x in rr if not x['tokens_equal']]
 summary.append({'arm':arm,'historical_full448_C':full['C'],'historical_common426_C':sum(x['old_correct'] for x in rr),'current_common426_C':sum(x['current_correct'] for x in rr),'excluded22_old_C':sum(pred[cell,x['identity']]['S2']['predicted_label']==gold[x['identity']]['gold_letter'] for x in removed),'directions':dict(Counter(x['direction'] for x in rr)),'old_U':sum(x['old_S2'] is None for x in rr),'current_U':sum(x['current_S2'] is None for x in rr),'tokens_equal':sum(x['tokens_equal'] for x in rr),'text_equal':sum(x['text_equal'] for x in rr),'prediction_equal':sum(x['old_S2']==x['current_S2'] for x in rr),'divergence_median':statistics.median(dif) if dif else None,'divergence_at_first_token':sum(v==0 for v in dif),'old_mean_length':statistics.mean(x['old_length'] for x in rr),'current_mean_length':statistics.mean(x['current_length'] for x in rr),'end_transition':dict(Counter(x['old_end']+' -> '+x['current_end'] for x in rr)),'outcome_transition':dict(Counter(('C' if x['old_correct'] else 'U' if x['old_S2'] is None else 'W')+' -> '+('C' if x['current_correct'] else 'U' if x['current_S2'] is None else 'W') for x in rr))})
assert [x['historical_full448_C'] for x in summary]==[226,244]
save('coverage.json',coverage);save('rows.json',rows);save('summary.json',summary);save('historical_envs.json',envs);save('historical_commands.json',cmds);save('verification.json',{'manifest_files_checked':len(m['files']),'file_size_errors':bad,'raw_records':len(raw),'cells':18,'unique_per_cell':448,'frozen_S2_reextracted_equal':8064,'old_and_current_extractor_AST_equal':True,'same426_comparisons':852,'input_token_exact_equal':852,'prompt_equal':852,'options_equal':852,'gold_equal':852,'missing_plan_references_declared':len(m['missing_plan_references']),'actual_missing_closed_raw':0})
with (O/'逐题比较.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,ensure_ascii=False,indent=2))
