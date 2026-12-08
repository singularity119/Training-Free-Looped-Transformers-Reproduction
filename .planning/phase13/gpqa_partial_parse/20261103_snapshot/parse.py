import json,re,importlib.util
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent; R=H.parents[3]
B=R/'.planning/phase13/gpqa_full/expand_20261103T024500Z'
spec=importlib.util.spec_from_file_location('format_helpers',R/'.planning/phase13/format_diagnosis/20261103_followup/diagnose.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
def jl(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def dump(name,x):(H/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 panel=jl(B/'panel.jsonl'); byid={x['identity']:x for x in panel}; arms=d.ARMS
 members=[]
 for m in json.loads((B/'reuse_mapping.json').read_text()):members.append(dict(m,origin='reused'))
 assert len(members)==768
 for p in sorted((B/'formal_r1/readback').glob('node-*/runs/worker-*/records/*.jsonl')):
  r=json.loads(p.read_text());members.append({k:r[k] for k in ['identity','cell_key','panel_index']}|{'raw_record':str(p),'origin':'new'})
 assert len(members)==2633 and len({(m['identity'],m['cell_key']) for m in members})==2633
 members.sort(key=lambda m:(m['panel_index'],arms.index(m['cell_key'])))
 for m in members:assert byid[m['identity']]['panel_index']==m['panel_index']
 assert not (H/'members.json').exists();dump('members.json',members)
 missing=[{'identity':p['identity'],'panel_index':p['panel_index'],'cell_key':a} for p in panel for a in arms if (p['identity'],a) not in {(m['identity'],m['cell_key']) for m in members}]
 assert len(missing)==55;dump('missing.json',missing)
 prompts={}
 for p in (B/'formal_r1/readback').glob('node-*/bootstrap/prepared_inputs.jsonl'):
  for x in jl(p):
   if x['identity'] in prompts:assert prompts[x['identity']]==x['prompt']
   prompts[x['identity']]=x['prompt']
 assert len(prompts)==448
 rows=[];review=[]
 for n,m in enumerate(members):
  r=json.loads(Path(m['raw_record']).read_text());assert (r['identity'],r['cell_key'])==(m['identity'],m['cell_key']) and r['target_gold_loaded']==False
  prompt=prompts[m['identity']]; opt=prompt.split('\nOptions:\n',1)[1].split("\nAnswer: Let's think step by step.",1)[0]
  matches=list(re.finditer(r'(?m)^([ABCD])\. ',opt));assert [x[1] for x in matches]==list('ABCD')
  options=[{'label':x[1],'text':opt[x.end():matches[i+1].start() if i+1<len(matches) else len(opt)].strip()} for i,x in enumerate(matches)]
  text=r['raw_completion'];cs=d.candidates(text,options,False);lines=text.splitlines();last=max((i+1 for i,x in enumerate(lines) if x.strip()),default=0)
  terminal=[c for c in cs if c['line_number']==last and c.get('value')]
  prediction=terminal[-1]['value'] if terminal else None
  row={'review_id':n,'identity':m['identity'],'panel_index':m['panel_index'],'cell_key':m['cell_key'],'origin':m['origin'],'raw_record':m['raw_record'],'prediction':prediction,'source':'script_terminal_explicit_v1' if prediction else 'pending_review','truncated':r['truncated'],'evidence':terminal[-1:]}
  rows.append(row)
  if prediction is None:
   review.append({'review_id':n,'options':options,'text':text,'candidates':cs,'truncated':r['truncated']})
 dump('script_predictions.json',rows);dump('blind_review.json',review)
 print(json.dumps({'rows':len(rows),'automatic':sum(x['prediction'] is not None for x in rows),'review':len(review),'review_truncated':sum(x['truncated'] for x in review),'automatic_truncated':sum(x['truncated'] and x['prediction'] is not None for x in rows)}))
if __name__=='__main__':main()
