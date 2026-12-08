"""Read-only scheduler and parser-artifact monitor; no automatic submissions."""
import datetime,json,pathlib,re,subprocess,sys,time,urllib.request
P=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else pathlib.Path(__file__).resolve().parent
CLI='/Users/singularity/.local/bin/ossutil';ENDPOINT='oss-cn-zhangjiakou.aliyuncs.com'

def oss_json(root,name):
    r=subprocess.run([CLI,'cat',root+name,'-e',ENDPOINT],capture_output=True,text=True,timeout=20)
    if r.returncode:
        if 'NoSuchKey' in r.stdout+r.stderr:return None
        raise RuntimeError('artifact_query_error')
    return json.JSONDecoder().raw_decode(r.stdout.lstrip())[0]

def classify_errors(value):
    if isinstance(value,dict):
        if value.get('extraction_status') in {'PARSER_ERROR','OUTER_TIMEOUT','ENVIRONMENT_ERROR'}:return True
        return any(classify_errors(v) for v in value.values())
    if isinstance(value,list):return any(classify_errors(v) for v in value)
    return False

def check():
    receipt=json.loads((P/'receipt.json').read_text());job=receipt['data']['modelTrainingJobId'];task=receipt['data']['globalParams']['modelTrainingTaskId'];deployment=json.loads((P/'deployment.json').read_text());root=deployment['oss_root']
    old=json.loads((P/'monitor_latest.json').read_text()) if (P/'monitor_latest.json').exists() else {}
    summary={'job':job,'task':task,'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'result_validation':'pending'}
    state='query_error';revision='query_error'
    try:
        url='https://quakestudio.alibaba-inc.com/openapi/autoModel/getTrainingJobInfo?empId=557030&projectName=volcano&modelTrainingJobId='+str(job)
        d=json.load(urllib.request.urlopen(urllib.request.Request(url,data=b'',method='POST'),timeout=20));assert d['success'] and d['data']['modelTrainingJobId']==job
        status=str(d['data']['jobStatus']).strip().upper();summary['status']=status
        states={'NEW':'waiting','PENDING':'waiting','WAITING':'waiting','QUEUEING':'waiting','RUNNING':'running','FINISHED':'success','COMPLETED':'success','SUCCESS':'success','SUCCEEDED':'success','FAILED':'failed','FAIL':'failed','STOPPED':'failed','STOPPING':'failed'}
        state=states.get(status,'unknown');revision='scheduler_'+status
        failures={name:oss_json(root,name) for name in ('parser_failure.json','failure.json')}
        failures={k:v for k,v in failures.items() if v is not None}
        if failures:
            (P/'failure_readback.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2))
            state='failed';revision='parser_or_runtime_failure';summary['artifact_failure']=True
        elif deployment['mode']=='formal' and state in ('running','success'):
            r=subprocess.run([CLI,'ls',root+'progress/','-e',ENDPOINT],capture_output=True,text=True,timeout=20)
            if r.returncode:raise RuntimeError('progress_query_error')
            counts=[int(x) for x in re.findall(r'progress-(\d+)\.json',r.stdout)]
            if counts:
                progress=oss_json(root,'progress/progress-%06d.json'%max(counts));assert progress
                summary['progress']=progress
                if any(progress.get('extraction_statuses',{}).get(k,0)>0 for k in ('PARSER_ERROR','OUTER_TIMEOUT','ENVIRONMENT_ERROR')):
                    state='failed';revision='parser_engineering_errors'
            if state=='success':
                done=oss_json(root,'formal_complete.json');seal=oss_json(root,'sealed/blind_seal.json')
                if done and seal:
                    (P/'formal_complete_readback.json').write_text(json.dumps(done,indent=2));(P/'blind_seal_readback.json').write_text(json.dumps(seal,indent=2))
                    valid=(done.get('records')==17035 and done.get('independently_reread')==17035 and done.get('engineering_errors')==0 and done.get('target_gold_loaded') is False and seal.get('expected_n')==17035 and seal.get('engineering_missing_n')==0 and seal.get('target_gold_loaded') is False)
                    summary['completion_markers_verified']=valid
                    if not valid:state='failed';revision='invalid_completion_markers'
                else:
                    first=old.get('completion_wait_started',time.time());summary['completion_wait_started']=first
                    state='running' if time.time()-first<300 else 'failed';revision='missing_completion_markers'
        elif deployment['mode']=='preflight' and state=='success':
            done=oss_json(root,'preflight_complete.json');summary['preflight']=done
            if not done or done.get('status')!='PREFLIGHT_PASS':state='failed';revision='preflight_not_passed'
    except Exception as error:
        state='query_error';revision=type(error).__name__;summary['query_error_type']=type(error).__name__
    summary['monitor_state']=state;summary['evidence_revision']=revision
    temp=P/'monitor_latest.tmp';temp.write_text(json.dumps(summary,ensure_ascii=False,indent=2));temp.replace(P/'monitor_latest.json')
    return {'tasks':[{'id':'job-'+str(job),'state':state,'evidence_revision':revision}],'validation':'pending'}

if __name__=='__main__':print(json.dumps(check()))
