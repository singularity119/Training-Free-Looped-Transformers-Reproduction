"""Gold-free full-readback admission and extraction. No cloud actions."""
import argparse,collections,datetime,importlib.util,json,random,re
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[4];P=B.parents[1]
N={'GPQA':448,'MMLU-Pro':1203,'LogiQA':256,'BBH':256}
TASKS={'logical_deduction_five_objects','tracking_shuffled_objects_five_objects','boolean_expressions','date_understanding'}
def read(p):return [json.loads(s) for s in Path(p).open()]
def write(p,rows):
 with p.open('x') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def strict(t,labels):
 m=re.fullmatch(r'Final answer: \(([A-Z])\)',t.rstrip().split('\n')[-1]);return m[1] if m and m[1] in labels else None

def main():
 a=argparse.ArgumentParser();a.add_argument('--index',required=True);a.add_argument('--native-inputs',required=True);a.add_argument('--output',required=True);args=a.parse_args()
 items=read(args.index);native={(x['bench'],x['identity']):x for x in read(args.native_inputs)}
 expected={(b,p,m,l) for b in N for p in ['fixed_t0','current_t'] for m in [1,2] for l in [.1,.5,.9,1.]};cells=collections.defaultdict(set);keys=set()
 for x in items:
  cell=(x['bench'],x['policy'],int(x['m']),float(x['lambda']));key=cell+(x['identity'],)
  assert cell in expected and key not in keys;keys.add(key);cells[cell].add(x['identity']);assert (x['bench'],x['identity']) in native
 assert set(cells)==expected and len(keys)==34608
 for (b,p,m,l),ids in cells.items():assert len(ids)==N[b] and ids=={i for bench,i in native if bench==b}
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(ROOT/'资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json'))
 spec=importlib.util.spec_from_file_location('diagnose',P/'format_diagnosis/20261103_followup/diagnose.py');diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)
 random.Random(20261118).shuffle(items);private=[];auto=[];review=[];native_cache={};timings=[]
 for num,x in enumerate(items):
  r=json.loads(Path(x['raw_path']).read_text());ref=native[x['bench'],x['identity']]
  refpath=ref['raw_path']
  if refpath not in native_cache:native_cache[refpath]=json.loads(Path(refpath).read_text())
  base=native_cache[refpath]
  assert r['identity']==x['identity'] and r['max_new_tokens']==8192 and r['target_gold_loaded'] is False
  for f in ['prompt','input_token_ids']:assert r[f]==base[f],(x['bench'],x['identity'],f)
  for f in ['choices','choice_labels','answer_spec']:
   if f in base:assert r[f]==base[f]
  ids=r['generated_token_ids'];assert len(ids)==r['generated_token_count'];assert tok.decode(ids,skip_special_tokens=False)==r['generated_text_with_special_tokens']
  t=tok.decode(ids[:2048],skip_special_tokens=False) if x['bench']=='MMLU-Pro' and len(ids)>2048 else r['raw_completion']
  rid=f'SFA{num:05d}';task=r.get('task',x['bench']);literal=task=='boolean_expressions';opts=ref.get('options',r.get('choices',r.get('answer_spec',{}).get('options',[]))) or []
  labels=['True','False'] if literal else ref.get('labels') or r.get('choice_labels') or r.get('answer_spec',{}).get('labels') or [z['label'] for z in opts]
  assert labels
  if opts and isinstance(opts[0],str):opts=[dict(label=k,text=v) for k,v in zip(labels,opts)]
  z={k:x[k] for k in ['bench','policy','m','lambda','identity','raw_path']};z.update(id=rid,task=task,truncated=r['truncated'],legal_labels=labels,elapsed_seconds=r.get('elapsed_seconds'))
  d=r["diagnostics"]
  z.update(direction_fit_count=d["fit_count"],direction_fit_ms=d["direction_gpu_event_ms"],direction_timing_method=d["gpu_timing_scope"],device=next(iter(d["fit_metadata_by_t"].values()))["device"])
  private.append(z)
  if x['bench'] in ['GPQA','MMLU-Pro']:auto.append(dict(id=rid,prediction=strict(t,labels),method='exact_final_line_v1',evidence=t.rstrip().split('\n')[-1]))
  else:
   cs=diag.candidates(t,opts,literal);last=max((i+1 for i,line in enumerate(t.splitlines()) if line.strip()),default=0);vals={c['value'] for c in cs if c.get('value')};tail=[c for c in cs if c['line_number']==last and c.get('value')]
   safe=not r['truncated'] and len(vals)==1 and tail and all(c.get('value') for c in cs)
   if safe:auto.append(dict(id=rid,prediction=tail[-1]['value'],method='semantic_automatic_terminal',evidence=tail[-1]['line']))
   else:review.append(dict(id=rid,options=opts,answer_domain=labels,truncated=r['truncated'],text=t))
  timings.append(dict(id=rid,bench=x['bench'],policy=x['policy'],m=x['m'],**{'lambda':x['lambda']},elapsed_seconds=r.get('elapsed_seconds'),direction_timing_raw=r.get('diagnostics',{}),runtime_evidence=r.get('runtime_evidence',{})))
 out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
 for name,rs in [('private.jsonl',private),('automatic.jsonl',auto),('blind_review.jsonl',review),('timing_evidence.jsonl',timings)]:write(out/name,rs)
 (out/'preparation.json').write_text(json.dumps(dict(rows=len(items),cells=len(cells),automatic=len(auto),review=len(review),gold_read=False,prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),science_runtime_validation='Acquisition verification packet must separately confirm config, estimator, seed, fit/use semantics and anomaly counts before scoring admission.'),indent=2))
 print((out/'preparation.json').read_text())
if __name__=='__main__':main()
