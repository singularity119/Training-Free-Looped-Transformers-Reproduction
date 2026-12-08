from pathlib import Path
P=Path(__file__).parent
old=P.parent/'gate_c_cpu_seal_20261031T165755Z'
s=(old/'start.py').read_text()
s=s.replace('def main(root):','def main(root, mode):')
s=s.replace("assert str(root)==config['cpu_output_root']", "assert str(root)==config['cpu_output_root']\n    assert mode in ('preflight','formal')\n    if mode == 'formal':\n        previous=pathlib.Path(config['preflight_root'])\n        passed=json.loads((previous/'preflight_complete.json').read_text())\n        assert passed['status']=='PREFLIGHT_PASS' and passed['engineering_errors']==0\n        for name in ('runtime.tar.gz','start.py','raw_sources.json'):\n            assert (previous/name).read_bytes()==(root/name).read_bytes(), name+' changed after preflight'")
s=s.replace("src=str(runtime/'src');initialize(src)","src=str(runtime/'src');initialize(src)\n        from tflt.loopscope.phase12_parser_resources import snapshot\n        from tflt.loopscope.phase12_followup_scoring import extract_one\n        assert 'torch' not in sys.modules\n        write(root/'parser_startup.json',snapshot())")
s=s.replace("output=root/'sealed';output.mkdir();", "if mode=='preflight':\n            run_preflight(root,src,expected,lookup,db)\n            return\n        output=root/'sealed';output.mkdir();")
s=s.replace("decisions=pool.map(extract,[(lookup[r['identity']],r['raw_completion']) for r in raws])", "decisions=list(pool.map(extract,[(lookup[r['identity']],r['raw_completion']) for r in raws]))\n                errors=[{'plan':plan,'extraction':decision} for plan,decision in zip(batch,decisions,strict=True) if engineering_errors(decision)]\n                if errors:\n                    write(root/'parser_failure.json',{'status':'PARSER_ENGINEERING_FAILED','batch_start':start,'errors':errors,'target_gold_loaded':False})\n                    raise RuntimeError('parser engineering failure; see parser_failure.json; success seal prohibited')")
s=s.replace("assert isinstance(item['extraction'],dict)","assert isinstance(item['extraction'],dict) and not engineering_errors(item['extraction'])")
s=s.replace("'parser_rule_scope':'Unchanged frozen B blind extract_one rules; CPU-only parallel orchestration'", "'parser_rule_scope':'Unchanged frozen B blind extract_one rules; lazy model imports, parser diagnostics and fail-fast orchestration'")
s=s.replace("'extraction_statuses':dict(parsers),'cell_counts'", "'extraction_statuses':dict(parsers),'engineering_errors':0,'cell_counts'")
s=s.replace("parser.add_argument('--root',required=True);args=parser.parse_args()", "parser.add_argument('--root',required=True);parser.add_argument('--mode',choices=['preflight','formal'],required=True);args=parser.parse_args()")
s=s.replace('try:main(args.root)','try:main(args.root,args.mode)')
helpers='''
def engineering_errors(value):
    if isinstance(value,dict):
        if value.get('extraction_status') in {'PARSER_ERROR','OUTER_TIMEOUT','ENVIRONMENT_ERROR','engineering_missing'}:
            return True
        return any(engineering_errors(v) for v in value.values())
    if isinstance(value,list):
        return any(engineering_errors(v) for v in value)
    return False


def run_preflight(root,src,expected,lookup,db):
    from tflt.loopscope.phase12_followup_acquisition import key
    from tflt.loopscope.phase12_followup_scoring import extract_one
    from tflt.loopscope.phase12_parser_resources import snapshot
    selected={};per_bench=collections.Counter();longest={}
    for plan in expected:
        raw=json.loads(db.execute('SELECT payload FROM raw WHERE id=?',(json.dumps(key(plan)),)).fetchone()[0])
        bench=plan['benchmark']; length=len(raw['raw_completion'])
        if bench not in longest or length>longest[bench][0]:longest[bench]=(length,plan,raw)
        limit=100 if bench in ('autologi','zebralogic') else 5
        if per_bench[bench]<limit:selected[key(plan)]=(plan,raw)
        per_bench[bench]+=1
    for length,plan,raw in longest.values():selected[key(plan)]=(plan,raw)
    items=list(selected.values())
    tasks=[(lookup[r['identity']],r['raw_completion']) for plan,r in items]
    synthetic=[
      ({'benchmark':'autologi','identity':'synthetic-auto'},"['red', 'blue']"),
      ({'benchmark':'zebralogic','identity':'synthetic-zebra'},'{"solution":{"House 1":{"Color":"red"}}}'),
      ({'benchmark':'aime2025','identity':'synthetic-aime'},'Answer: 42'),
      ({'benchmark':'livecodebench','identity':'synthetic-lcb'},'```python\\nprint(42)\\n```'),
      ({'benchmark':'supergpqa','identity':'synthetic-super','options':['red','blue','green','white']},'Answer: A'),
    ]
    all_tasks=synthetic+tasks
    serial=[extract_one(*task) for task in all_tasks]
    assert not any(engineering_errors(d) for d in serial),'serial parser engineering error'
    assert all(d['extraction_status']=='ok' for d in serial[:5]),'synthetic success required'
    assert serial[4]['author_control']['extraction_status']=='ok'
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(src,)) as pool:
        parallel=list(pool.map(extract,all_tasks))
    assert serial==parallel,'serial/parallel full decisions differ'
    assert not any(engineering_errors(d) for d in parallel)
    assert engineering_errors({'author_control':{'extraction_status':'PARSER_ERROR'}})
    assert engineering_errors({'primary':{'extraction_status':'OUTER_TIMEOUT'}})
    assert not engineering_errors({'extraction_status':'no_complete_json'})
    counts=collections.Counter((task[0]['benchmark'],d['extraction_status']) for task,d in zip(tasks,serial[5:],strict=True))
    write(root/'preflight_decisions.json',{'synthetic':serial[:5],'real':[{'plan':p,'raw_chars':len(r['raw_completion']),'decision':d} for (p,r),d in zip(items,serial[5:],strict=True)],'target_gold_loaded':False})
    report={'status':'PREFLIGHT_PASS','real_samples':len(tasks),'synthetic_samples':5,'engineering_errors':0,'serial_parallel_exact':True,'nested_error_guard_pass':True,'all_raw_validated':17035,'platform':platform.platform(),'python':sys.version,'parent_memory':snapshot(),'torch_imported': 'torch' in sys.modules,'maximum_raw_chars':{b:x[0] for b,x in longest.items()},'status_counts':[{'benchmark':b,'status':s,'n':n} for (b,s),n in counts.items()],'target_gold_loaded':False}
    write(root/'preflight_complete.json',report)
    assert json.loads((root/'preflight_complete.json').read_text())==report
    print(json.dumps(report),flush=True)

'''
s=s.replace("if __name__=='__main__':",helpers+"if __name__=='__main__':")
out=P.parents[2]/'scripts/loopscope/phase12_cpu_seal.py'
# P is repo/.planning/phase12/attempt, parents[2] is repo.
out.write_text(s)
print(out)
