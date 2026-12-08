import csv,json,collections,hashlib
from pathlib import Path
b=Path(__file__).parent;o=Path('/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/mmlupro_two_parser_20261116');old=b.parent/'mmlupro10_20261110/scoring_20261110'
def jl(p):return [json.loads(l) for l in p.open()]
def cr(n):return list(csv.DictReader((o/n).open(encoding='utf-8-sig')))
r=jl(b/'sealed_predictions.jsonl');gold={x['identity']:x['answer_index'] for x in jl(old/'gold_join.jsonl')};oldp={(x['group_id'],x['identity']):x['prediction'] for x in jl(old/'sealed_predictions.jsonl')};counts=collections.Counter();sets=collections.defaultdict(set);seen=set();dv=collections.Counter();diffkeys=set();pq={(x['group_id'],x['identity']):x for x in cr('per_question.csv')}
assert len(pq)==len(r)==21654
for x in r:
 key=x['group_id'],x['identity'];assert key not in seen;seen.add(key);sets[key[0]].add(key[1]);raw=json.loads(Path(x['raw_path']).read_text());t=raw['raw_completion'].rstrip();last=t[t.rfind('\n')+1:]
 # Independent literal shape check, no parser module or regex imported.
 letter=last[15:16] if len(last)==17 and last[:15]=='Final answer: (' and last[-1:]==')' else None
 if letter not in raw['choice_labels']:letter=None
 assert x['B']==letter,(x['review_id'],'B')
 for v in ['A','B']:
  a=x[v];c='U' if a is None else 'C' if ord(a)-65==gold[key[1]] else 'W';counts[key[0],v,c]+=1
  assert pq[key][v+'_outcome']==c
  assert pq[key][v]==(a or '')
  dv[key[0],v]+=a!=oldp[key]
 if x['A']!=x['B'] or x['A']!=oldp[key] or x['B']!=oldp[key]:diffkeys.add(key)
assert len(sets)==18 and all(len(s)==1203 and s==next(iter(sets.values())) for s in sets.values())
summary=cr('summary.csv')
for x in summary:
 g=x['group_id'];assert int(x['N'])==1203
 for v in ['A','B']:
  for c in 'CWU':assert int(x[v+'_'+c])==counts[g,v,c]
  assert abs(float(x[v+'_ACC'])-counts[g,v,'C']/1203)<1e-12
  assert int(x[v+'_diff_v1'])==dv[g,v]
  assert abs(float(x[v+'_delta_Native_pp'])-100*(counts[g,v,'C']-counts['Native',v,'C'])/1203)<1e-12
  if x['k']:
   ref='LoopK'+x['k'];assert abs(float(x[v+'_delta_Loop_pp'])-100*(counts[g,v,'C']-counts[ref,v,'C'])/1203)<1e-12
 assert abs(float(x['A_minus_B_pp'])-100*(counts[g,'A','C']-counts[g,'B','C'])/1203)<1e-12
for x in cr('comparisons.csv'):
 g,v,ref=x['group_id'],x['view'],x['reference'];ids=sets[g]
 gain=sum(pq[g,i][v+'_outcome']=='C' and pq[ref,i][v+'_outcome']!='C' for i in ids);loss=sum(pq[g,i][v+'_outcome']!='C' and pq[ref,i][v+'_outcome']=='C' for i in ids)
 assert int(x['gain'])==gain and int(x['loss'])==loss
 assert abs(float(x['delta_pp'])-100*(gain-loss)/1203)<1e-12
assert {(x['group_id'],x['identity']) for x in cr('differences.csv')}==diffkeys
assert hashlib.sha256((b/'sealed_predictions.jsonl').read_bytes()).hexdigest()==json.loads((b/'prediction_seal.json').read_text())['sha256']
a=dict(status='VERIFIED',rows=21654,groups=18,N=1203,coverage_complete=True,B_independent_raw_checks=21654,counts_and_baseline_deltas_match=True,paired_gain_loss_match=True,difference_details_complete=True,prediction_seal_unchanged=True)
(o/'independent_check.json').write_text(json.dumps(a,indent=2)+'\n');(o/'independent_check.py').write_text(Path(__file__).read_text());print(a)
