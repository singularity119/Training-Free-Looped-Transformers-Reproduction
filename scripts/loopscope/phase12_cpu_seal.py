#!/usr/bin/env python3
"""CPU-only blind seal of already-validated raw; no model, gold, or code execution."""
import argparse, collections, concurrent.futures, datetime, json, multiprocessing, os, pathlib, platform, shutil, sqlite3, sys, tarfile, tempfile, time, traceback

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f: json.dump(value, f, ensure_ascii=False, indent=2)

def initialize(src):
    sys.path.insert(0, src)

def extract(task):
    from tflt.loopscope.phase12_followup_scoring import extract_one
    assert 'torch' not in sys.modules, 'parser process imported model runtime'
    row, raw = task
    return extract_one(row, raw)

def main(root, mode):
    # AutoLogi stores repr(literal_eval(...)); unordered sets otherwise acquire
    # different textual orders in independently spawned Python processes.
    # Every parser runs in a fresh child, so freezing its interpreter seed here
    # preserves the frozen literal parser while making its representation stable.
    os.environ['PYTHONHASHSEED'] = '0'
    root=pathlib.Path(root);config=json.loads((root/'config.json').read_text());started=time.monotonic()
    assert str(root)==config['cpu_output_root']
    assert mode in ('preflight','formal')
    if mode == 'formal':
        previous=pathlib.Path(config['preflight_root'])
        passed=json.loads((previous/'preflight_complete.json').read_text())
        assert passed['status']=='PREFLIGHT_PASS' and passed['engineering_errors']==0
        for name in ('runtime.tar.gz','start.py','raw_sources.json'):
            assert (previous/name).read_bytes()==(root/name).read_bytes(), name+' changed after preflight'
    assert not (root/'sealed').exists(), 'fresh output required'
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','').strip() or os.environ['CUDA_VISIBLE_DEVICES'] in ('-1','NoDevFiles','void')
    write(root/'cpu_started.json',{'status':'CPU_SEAL_STARTED','python':sys.version,'platform':platform.platform(),'workers':6,'parser_python_hash_seed':os.environ['PYTHONHASHSEED'],'source_commit':config['source_commit'],'target_gold_loaded':False})
    with tempfile.TemporaryDirectory(prefix='p12-cpu-seal-') as tmp:
        work=pathlib.Path(tmp);runtime=work/'runtime';runtime.mkdir()
        with tarfile.open(root/'runtime.tar.gz') as tar:
            for m in tar.getmembers():
                assert not pathlib.Path(m.name).is_absolute() and '..' not in pathlib.Path(m.name).parts
            tar.extractall(runtime)
        src=str(runtime/'src');initialize(src)
        from tflt.loopscope.phase12_parser_resources import snapshot
        from tflt.loopscope.phase12_followup_scoring import extract_one
        assert 'torch' not in sys.modules
        write(root/'parser_startup.json',snapshot())
        from tflt.loopscope.phase12_followup_acquisition import load_inputs, key, validate_raw
        from tflt.loopscope.phase12_followup_population import schedule_for_plan, validate_expected
        inference=work/'inference';inference.mkdir()
        for bench,source in config['inference_files'].items():
            assert '/inference/' in source and source.endswith('.jsonl')
            shutil.copyfile(source,inference/(bench+'.jsonl'))
        rows=load_inputs(inference);expected=schedule_for_plan(rows,config['population_plan']);validate_expected(rows,expected,config['population_plan']);assert len(expected)==17035
        planned={key(x):x for x in expected};lookup={x['identity']:x for x in rows}
        rawfile=work/'raw.jsonl';excluded=0
        with rawfile.open('w') as dst:
            for source in json.loads((root/'raw_sources.json').read_text()):
                assert source.endswith('/records.jsonl') and '/phase12/gate_c/' in source
                with open(source) as inp:
                    for line in inp:
                        raw=json.loads(line)
                        if raw['status']=='ENGINEERING_FAILED':
                            excluded+=1;continue
                        assert raw['status']=='OK'
                        dst.write(line if line.endswith('\n') else line+'\n')
        assert excluded==16
        db=sqlite3.connect(work/'raw.sqlite');db.execute('CREATE TABLE raw (id TEXT PRIMARY KEY, payload TEXT NOT NULL)');n=0
        with rawfile.open() as f:
            for line in f:
                raw=json.loads(line);k=key(raw);validate_raw(raw,planned[k]);db.execute('INSERT INTO raw VALUES (?,?)',(json.dumps(k),line));n+=1
        db.commit();assert n==17035
        write(root/'raw_validation.json',{'status':'ALL_RAW_VALIDATED','records':n,'unique':n,'missing':0,'source_commit':config['source_commit'],'target_gold_loaded':False})
        if mode=='preflight':
            run_preflight(root,src,expected,lookup,db)
            return
        output=root/'sealed';output.mkdir();counts=collections.Counter();eos=collections.Counter();parsers=collections.Counter();tokens=0;closed=0
        local_merged=work/'raw_and_extractions.jsonl'
        with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(src,)) as pool, local_merged.open('w') as merged:
            for start in range(0,n,100):
                batch=expected[start:start+100]
                raws=[json.loads(db.execute('SELECT payload FROM raw WHERE id=?',(json.dumps(key(plan)),)).fetchone()[0]) for plan in batch]
                decisions=list(pool.map(extract,[(lookup[r['identity']],r['raw_completion']) for r in raws]))
                errors=[{'plan':plan,'extraction':decision} for plan,decision in zip(batch,decisions,strict=True) if engineering_errors(decision)]
                if errors:
                    write(root/'parser_failure.json',{'status':'PARSER_ENGINEERING_FAILED','batch_start':start,'errors':errors,'target_gold_loaded':False})
                    raise RuntimeError('parser engineering failure; see parser_failure.json; success seal prohibited')
                chunk=work/'chunk.jsonl'
                with chunk.open('w') as f:
                    for plan,raw,decision in zip(batch,raws,decisions,strict=True):
                        item={**plan,'raw_record':raw,'extraction':decision,'target_gold_loaded':False};line=json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n';f.write(line);merged.write(line)
                        counts[(plan['benchmark'],plan['cell_key'])]+=1;eos[str(raw['eos_reached'])]+=1;tokens+=raw['generated_token_count'];parsers[decision.get('extraction_status','unknown')]+=1;closed+=1
                dest=output/'chunks'/('part-%06d.jsonl'%start);dest.parent.mkdir(exist_ok=True);shutil.copyfile(chunk,dest)
                write(root/'progress'/('progress-%06d.json'%closed),{'completed':closed,'planned':n,'elapsed_seconds':time.monotonic()-started,'extraction_statuses':dict(parsers),'target_gold_loaded':False})
                print(json.dumps({'event':'BLIND_EXTRACTION_PROGRESS','completed':closed,'planned':n}),flush=True)
        assert closed==n
        # Independently reread every raw/extraction before publishing the final completion marker.
        with local_merged.open() as f:
            for plan,line in zip(expected,f,strict=True):
                item=json.loads(line);assert key(item)==key(plan) and item['target_gold_loaded'] is False;validate_raw(item['raw_record'],plan);assert isinstance(item['extraction'],dict) and not engineering_errors(item['extraction'])
        shutil.copyfile(local_merged,output/'raw_and_extractions.jsonl')
        reread=0
        with (output/'raw_and_extractions.jsonl').open() as f:
            for plan,line in zip(expected,f,strict=True):
                item=json.loads(line);assert key(item)==key(plan);validate_raw(item['raw_record'],plan);reread+=1
        assert reread==n
        seal={'schema':'loopscope.phase12.followup.subset.scoring.v1','scope':'FORMAL_TEST','planned_records':expected,'records_file':'raw_and_extractions.jsonl','expected_n':n,'raw_received_n':n,'engineering_missing_n':0,'all_planned_identities_recorded':True,'acquisition_complete':True,'both_supergpqa_decisions_sealed':True,'target_gold_loaded':False,'parser_runtime':{'python':platform.python_version(),'platform':platform.system(),'parser_python_hash_seed':os.environ['PYTHONHASHSEED']},'source_commit':config['source_commit'],'prior_roots':config['prior_roots']+[config['source_gpu_root']],'population_plan':config['population_plan'],'scientific_scope':'USER_REDUCED_EXPLORATORY_SUBSAMPLE','aime_rollouts_per_question':8,'aime_records_per_cell':240,'aime_metric':'Mean accuracy=correct_count/240 per cell; not pass@8 or majority vote','parser_rule_scope':'Unchanged frozen B blind extract_one rules; lazy model imports, parser diagnostics and fail-fast orchestration','retained_extra_n':0,'all_prior_closed_raw_validated':True,'extras_policy':'Original archives preserved; not included in reduced main score'}
        write(output/'blind_seal.json',seal)
        write(root/'formal_complete.json',{'status':'RAW_AND_BLIND_EXTRACTION_SEALED','records':n,'independently_reread':reread,'source_commit':config['source_commit'],'target_gold_loaded':False,'blind_seal':str(output/'blind_seal.json'),'generated_tokens':tokens,'eos_counts':dict(eos),'extraction_statuses':dict(parsers),'engineering_errors':0,'cell_counts':[{'benchmark':b,'cell_key':c,'n':n} for (b,c),n in counts.items()],'elapsed_seconds':time.monotonic()-started})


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
      ({'benchmark':'livecodebench','identity':'synthetic-lcb'},'```python\nprint(42)\n```'),
      ({'benchmark':'supergpqa','identity':'synthetic-super','options':['red','blue','green','white']},'Answer: A'),
    ]
    all_tasks=synthetic+tasks
    serial=[extract_one(*task) for task in all_tasks]
    assert not any(engineering_errors(d) for d in serial),'serial parser engineering error'
    assert all(d['extraction_status']=='ok' for d in serial[:5]),'synthetic success required'
    assert serial[4]['author_control']['extraction_status']=='ok'
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(src,)) as pool:
        parallel=list(pool.map(extract,all_tasks))
    write(root/'preflight_comparison.json',{'synthetic_n':5,'sample_identities':[p for p,r in items],
          'serial':serial,'parallel':parallel,'parser_python_hash_seed':os.environ.get('PYTHONHASHSEED'),
          'target_gold_loaded':False})
    assert serial==parallel,'serial/parallel full decisions differ; see preflight_comparison.json'
    assert not any(engineering_errors(d) for d in parallel)
    assert engineering_errors({'author_control':{'extraction_status':'PARSER_ERROR'}})
    assert engineering_errors({'primary':{'extraction_status':'OUTER_TIMEOUT'}})
    assert not engineering_errors({'extraction_status':'no_complete_json'})
    counts=collections.Counter((task[0]['benchmark'],d['extraction_status']) for task,d in zip(tasks,serial[5:],strict=True))
    write(root/'preflight_decisions.json',{'synthetic':serial[:5],'real':[{'plan':p,'raw_chars':len(r['raw_completion']),'decision':d} for (p,r),d in zip(items,serial[5:],strict=True)],'target_gold_loaded':False})
    report={'status':'PREFLIGHT_PASS','real_samples':len(tasks),'synthetic_samples':5,'engineering_errors':0,'serial_parallel_exact':True,'nested_error_guard_pass':True,'all_raw_validated':17035,'platform':platform.platform(),'python':sys.version,'parent_memory':snapshot(),'torch_imported': 'torch' in sys.modules,'parser_python_hash_seed':os.environ['PYTHONHASHSEED'],'maximum_raw_chars':{b:x[0] for b,x in longest.items()},'status_counts':[{'benchmark':b,'status':s,'n':n} for (b,s),n in counts.items()],'target_gold_loaded':False}
    write(root/'preflight_complete.json',report)
    assert json.loads((root/'preflight_complete.json').read_text())==report
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--mode',choices=['preflight','formal'],required=True);args=parser.parse_args()
    try:main(args.root,args.mode)
    except BaseException as exc:
        write(pathlib.Path(args.root)/'failure.json',{'status':'CPU_SEAL_FAILED','exception':repr(exc),'traceback':traceback.format_exc(),'target_gold_loaded':False});raise
