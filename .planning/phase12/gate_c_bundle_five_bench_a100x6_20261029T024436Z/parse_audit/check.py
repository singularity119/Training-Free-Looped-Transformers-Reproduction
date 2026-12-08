import pathlib,json,time,collections
from tflt.loopscope.phase12_followup_acquisition import validate_raw,key
from tflt.loopscope.phase12_followup_scoring import extract_one
P=pathlib.Path(__file__).parent
if __name__=='__main__':
 schedule=json.JSONDecoder().raw_decode((P/'schedule.json.txt').read_text())[0];lookup={key(r):r for r in schedule}
 inputs={r['identity']:r for r in map(json.loads,(P/'supergpqa_inference.jsonl').open())}
 rows=list(map(json.loads,(P/'sample_worker_records.jsonl').open()));counts=collections.Counter();samples={};ids=set()
 for r in rows:
  validate_raw(r,lookup[key(r)]);assert key(r) not in ids;ids.add(key(r));counts[r['benchmark']]+=1
  if len(samples.setdefault(r['benchmark'],[]))<5:samples[r['benchmark']].append(r)
 report={'raw_validated':len(rows),'by_benchmark':dict(counts),'sample_decisions':[],'target_gold_loaded':False}
 print('RAW_VALIDATED',len(rows),dict(counts),flush=True)
 for bench,rs in samples.items():
  for r in rs:
   row=inputs[r['identity']] if bench=='supergpqa' else {'identity':r['identity'],'benchmark':bench}
   start=time.monotonic();d=extract_one(row,r['raw_completion']);out={'identity':r['identity'],'benchmark':bench,'seconds':time.monotonic()-start,'status':d.get('extraction_status'),'author_status':d.get('author_control',{}).get('extraction_status')};report['sample_decisions'].append(out);print(json.dumps(out),flush=True)
   (P/'parse_report.json').write_text(json.dumps(report,indent=2))
