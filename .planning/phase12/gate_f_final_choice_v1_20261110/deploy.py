"""Publish the sealed code subset on a fresh prefix and submit one CPU job."""
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request


RUN=Path(__file__).resolve().parent
OLD=RUN.parent/'gate_f_20261101T1400'
OSS='/Users/singularity/.local/bin/ossutil'
ENDPOINT='oss-cn-zhangjiakou.aliyuncs.com'
OSS_ROOT='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_f/final_choice_v1_20261110/'
ROOT='/jindofs_temp/users/557030/tflt/phase12/gate_f/final_choice_v1_20261110'


def write(name,data,folder=RUN):
    with (folder/name).open('x') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2)


def oss(args):
    result=subprocess.run([OSS,*args,'-e',ENDPOINT,'--retry-times','0'],capture_output=True,text=True,timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout[-400:]+result.stderr[-400:])
    return result.stdout


def main():
    assert json.loads((RUN/'prediction_seal.json').read_text())['records']==17035
    assert sys.argv[1:]==['--probe-retry'], 'fresh retry flag required'
    failed=json.loads((RUN/'terminal.json').read_text())
    probe=json.loads((RUN/'attempt1_isolation_probe.json').read_text())
    assert failed['status']=='FAILED' and probe['candidate_executed'] is False and probe['private_payload_decoded'] is False
    folder=RUN/'attempt2'
    folder.mkdir(exist_ok=False)
    remote=ROOT+'_r2'
    remote_oss=OSS_ROOT.rstrip('/')+'_r2/'
    assert 'Object Number is: 0' in oss(['ls',remote_oss])
    old_config=json.loads((OLD/'config.json').read_text())
    config={k:old_config[k] for k in ('vendor_root','scoring_root')}
    config['old_scored']='/jindofs_temp/users/557030/tflt/phase12/gate_f/subset_20261101T1400/code/scored.jsonl'
    write('config.json',config,folder)
    with tarfile.open(OLD/'payload.tar.gz') as source, tarfile.open(folder/'payload.tar.gz','x:gz') as archive:
        for member in source.getmembers():
            archive.addfile(member,source.extractfile(member) if member.isfile() else None)
        archive.add(RUN/'score.py',arcname='score.py')
        archive.add(RUN/'probe_readback.py',arcname='probe_readback.py')
    submit=json.loads((OLD/'submission.json').read_text())
    submit.update(job_name='expr_p5_i4_v1_r2_20261110230000',entry_file=remote+'/start.py',
        training_start_params=' --root '+remote,
        model_task_desc='LoopScope Phase12最终选择v1重评重试。复用Qwen3-4B五组AutoLogi与LCB共5835条封存预测，CPU-8直接读回内核NoNewPrivs后隔离评分，复用集合等价候选旧判分。原31条异常单列，输出汇总与变更记录。')
    write('submission.json',submit,folder)
    argv=['/Users/singularity/.local/bin/quakecmd','train']
    for field,value in submit.items():
        argv.extend(['--'+field,str(value)])
    write('submit_command.json',argv,folder)
    for name in ('start.py','code_predictions.jsonl','prediction_seal.json','literal_equivalence.json'):
        oss(['cp',str(RUN/name),remote_oss+name])
    for name in ('config.json','payload.tar.gz','submission.json'):
        oss(['cp',str(folder/name),remote_oss+name])
    write('publication.json',{'oss_root':remote_oss,'jindo_root':remote},folder)
    write('submission_started.json',{'time':time.time()},folder)
    receipt=None
    with (folder/'submit.log').open('x') as stream:
        child=subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(120):
                time.sleep(1)
                log=(folder/'submit.log').read_text()
                match=re.search(r'https://quakestudio\.alibaba-inc\.com/openapi/autoModel/getTrainingJobInfo\?empId=557030&projectName=volcano&modelTrainingJobId=\d+',log)
                if match:
                    receipt=json.load(urllib.request.urlopen(urllib.request.Request(match[0],data=b'',method='POST'),timeout=20))
                    assert receipt['success'] and receipt['data']['modelTaskName']==submit['job_name']
                    break
                if child.poll() is not None:
                    break
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
                child.wait(timeout=15)
    if receipt is None:
        raise RuntimeError('submission_unconfirmed_read_log_before_any_retry')
    write('receipt.json',receipt,folder)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
