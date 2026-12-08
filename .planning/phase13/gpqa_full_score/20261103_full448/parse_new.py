import json,re,importlib.util
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3];B=R/'.planning/phase13/gpqa_full/expand_20261103T024500Z';OLD=R/'.planning/phase13/gpqa_partial_parse/20261103_snapshot'
def read(p):return json.loads(p.read_text())
def jl(p):return [json.loads(x) for x in p.read_text().splitlines()]
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
spec=importlib.util.spec_from_file_location('helpers',R/'.planning/phase13/format_diagnosis/20261103_followup/diagnose.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
old=read(OLD/'predictions_sealed.json');idx=jl(B/'final_verification/blind_extractions.jsonl');by={(x['identity'],x['cell_key']):x for x in idx};assert len(idx)==len(by)==2688;seen=set()
for x in old:
 k=x['identity'],x['cell_key'];m=by[k];assert x['raw_record']==m['raw_record'];assert x['panel_index']==m['panel_index'];seen.add(k)
assert len(seen)==2633
new=[x for x in idx if (x['identity'],x['cell_key']) not in seen];assert len(new)==55 and all(x['origin']=='repair8_r3' for x in new)
assert {(x['identity'],x['cell_key']) for x in new}=={(x['identity'],x['cell_key']) for x in read(OLD/'missing.json')}
prompts={}
for p in (B/'formal_r1/readback').glob('node-*/bootstrap/prepared_inputs.jsonl'):
 for x in jl(p):prompts[x['identity']]=x['prompt']
rows=[];review=[]
for n,m in enumerate(new):
 raw=read(Path(m['raw_record']));assert raw['identity']==m['identity'] and raw['cell_key']==m['cell_key'];assert raw['target_gold_loaded']==False
 prompt=prompts[m['identity']];opt=prompt.split('\nOptions:\n',1)[1].split("\nAnswer: Let's think step by step.",1)[0];matches=list(re.finditer(r'(?m)^([ABCD])\. ',opt));assert [x[1] for x in matches]==list('ABCD');options=[{'label':x[1],'text':opt[x.end():matches[i+1].start() if i+1<len(matches) else len(opt)].strip()} for i,x in enumerate(matches)];text=raw['raw_completion'];cs=d.candidates(text,options,False);last=max((i+1 for i,s in enumerate(text.splitlines()) if s.strip()),default=0);terminal=[c for c in cs if c['line_number']==last and c.get('value')];pred=terminal[-1]['value'] if terminal else None
 rows.append({'review_id':n,'identity':m['identity'],'panel_index':m['panel_index'],'cell_key':m['cell_key'],'origin':'repair8_r3','raw_record':m['raw_record'],'prediction':pred,'source':'script_terminal_explicit_v1' if pred else 'pending_review','truncated':raw['truncated'],'evidence':terminal[-1:]})
 if pred is None:review.append({'review_id':n,'options':options,'text':text,'candidates':cs,'truncated':raw['truncated']})
save('new_script_predictions.json',rows);save('blind_review.json',review);save('inheritance_check.json',{'old_predictions':2633,'raw_paths_equal':2633,'panel_indices_equal':2633,'new_pairs':55,'matches_old_missing_set':True,'gold_accessed':False})
print('new',55,'automatic',55-len(review),'review',len(review))
for x in review:print(json.dumps({'review_id':x['review_id'],'options':x['options'],'truncated':x['truncated'],'tail':x['text'][-9000:],'candidates':x['candidates'][-5:]},ensure_ascii=False))
