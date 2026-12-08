import concurrent.futures,json,pathlib,sys,multiprocessing
import start
if __name__=='__main__':
 old=pathlib.Path('.planning/phase12/gate_c_bundle_five_bench_a100x6_20261029T024436Z');src=str((old/'parse_audit/frozen/src').resolve());start.initialize(src)
 from tflt.loopscope.phase12_followup_scoring import extract_one
 rows=list(map(json.loads,(old/'parse_audit/sample_worker_records.jsonl').open()));sup={r['identity']:r for r in map(json.loads,(old/'parse_audit/supergpqa_inference.jsonl').open())};chosen={}
 for r in rows:chosen.setdefault(r['benchmark'],r)
 tasks=[(sup[r['identity']] if b=='supergpqa' else {'benchmark':b,'identity':r['identity']},r['raw_completion']) for b,r in chosen.items()]
 serial=[extract_one(*t) for t in tasks]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn'),initializer=start.initialize,initargs=(src,)) as pool:parallel=list(pool.map(start.extract,tasks))
 assert serial==parallel
 print('FROZEN_SERIAL_PARALLEL_EXACT_DECISION_MATCH',len(tasks))
