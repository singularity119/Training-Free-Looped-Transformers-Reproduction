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
    row, raw = task
    return extract_one(row, raw)

def main(root):
    root=pathlib.Path(root);config=json.loads((root/'config.json').read_text());started=time.monotonic()
    assert str(root)==config['cpu_output_root']
    assert not (root/'sealed').exists(), 'fresh output required'
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','').strip() or os.environ['CUDA_VISIBLE_DEVICES'] in ('-1','NoDevFiles','void')
    write(root/'cpu_started.json',{'status':'CPU_SEAL_STARTED','python':sys.version,'platform':platform.platform(),'workers':6,'source_commit':config['source_commit'],'target_gold_loaded':False})
    with tempfile.TemporaryDirectory(prefix='p12-cpu-seal-') as tmp:
        work=pathlib.Path(tmp);runtime=work/'runtime';runtime.mkdir()
        with tarfile.open(root/'runtime.tar.gz') as tar:
            for m in tar.getmembers():
                assert not pathlib.Path(m.name).is_absolute() and '..' not in pathlib.Path(m.name).parts
            tar.extractall(runtime)
        src=str(runtime/'src');initialize(src)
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
        output=root/'sealed';output.mkdir();counts=collections.Counter();eos=collections.Counter();parsers=collections.Counter();tokens=0;closed=0
        local_merged=work/'raw_and_extractions.jsonl'
        with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(src,)) as pool, local_merged.open('w') as merged:
            for start in range(0,n,100):
                batch=expected[start:start+100]
                raws=[json.loads(db.execute('SELECT payload FROM raw WHERE id=?',(json.dumps(key(plan)),)).fetchone()[0]) for plan in batch]
                decisions=pool.map(extract,[(lookup[r['identity']],r['raw_completion']) for r in raws])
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
                item=json.loads(line);assert key(item)==key(plan) and item['target_gold_loaded'] is False;validate_raw(item['raw_record'],plan);assert isinstance(item['extraction'],dict)
        shutil.copyfile(local_merged,output/'raw_and_extractions.jsonl')
        reread=0
        with (output/'raw_and_extractions.jsonl').open() as f:
            for plan,line in zip(expected,f,strict=True):
                item=json.loads(line);assert key(item)==key(plan);validate_raw(item['raw_record'],plan);reread+=1
        assert reread==n
        seal={'schema':'loopscope.phase12.followup.subset.scoring.v1','scope':'FORMAL_TEST','planned_records':expected,'records_file':'raw_and_extractions.jsonl','expected_n':n,'raw_received_n':n,'engineering_missing_n':0,'all_planned_identities_recorded':True,'acquisition_complete':True,'both_supergpqa_decisions_sealed':True,'target_gold_loaded':False,'parser_runtime':{'python':platform.python_version(),'platform':platform.system()},'source_commit':config['source_commit'],'prior_roots':config['prior_roots']+[config['source_gpu_root']],'population_plan':config['population_plan'],'scientific_scope':'USER_REDUCED_EXPLORATORY_SUBSAMPLE','aime_rollouts_per_question':8,'aime_records_per_cell':240,'aime_metric':'Mean accuracy=correct_count/240 per cell; not pass@8 or majority vote','parser_rule_scope':'Unchanged frozen B blind extract_one rules; CPU-only parallel orchestration','retained_extra_n':0,'all_prior_closed_raw_validated':True,'extras_policy':'Original archives preserved; not included in reduced main score'}
        write(output/'blind_seal.json',seal)
        write(root/'formal_complete.json',{'status':'RAW_AND_BLIND_EXTRACTION_SEALED','records':n,'independently_reread':reread,'source_commit':config['source_commit'],'target_gold_loaded':False,'blind_seal':str(output/'blind_seal.json'),'generated_tokens':tokens,'eos_counts':dict(eos),'extraction_statuses':dict(parsers),'cell_counts':[{'benchmark':b,'cell_key':c,'n':n} for (b,c),n in counts.items()],'elapsed_seconds':time.monotonic()-started})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);args=parser.parse_args()
    try:main(args.root)
    except BaseException as exc:
        write(pathlib.Path(args.root)/'failure.json',{'status':'CPU_SEAL_FAILED','exception':repr(exc),'traceback':traceback.format_exc(),'target_gold_loaded':False});raise
