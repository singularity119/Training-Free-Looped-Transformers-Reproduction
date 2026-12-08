"""Read only the exact Gate A task; status metadata and safe bootstrap receipts."""
import datetime
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent


def read_oss(uri):
    result = subprocess.run(['/Users/singularity/.local/bin/ossutil', 'cat', uri,
        '--endpoint', 'oss-cn-zhangjiakou.aliyuncs.com', '--retry-times', '0',
        '--connect-timeout', '5', '--read-timeout', '15'], capture_output=True, text=True, timeout=20)
    if result.returncode:
        if 'NoSuchKey' in result.stdout + result.stderr:
            return None
        raise RuntimeError('ARTIFACT_QUERY_FAILED')
    return json.JSONDecoder().raw_decode(result.stdout.lstrip())[0]


def main():
    bundle = Path(json.loads((ROOT / 'active.json').read_text())['bundle'])
    receipt = json.loads((bundle / 'receipt.json').read_text())
    config = json.loads((bundle / 'package/config.json').read_text())
    job = receipt['modelTrainingJobId']
    latest = {'job_id': job, 'run_id': config['run_id'],
              'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    state, revision = 'query_error', 'query_error'
    try:
        request = urllib.request.Request(receipt['trainingJobInfoUrl'], data=b'', method='POST')
        reply = json.load(urllib.request.urlopen(request, timeout=20))
        data = reply['data']
        assert reply['success'] and data['modelTrainingJobId'] == job
        assert data['modelTaskName'] == receipt['modelTaskName']
        status = data['jobStatus'].strip().upper()
        latest.update(platform_status=status, trainingStartTime=data.get('trainingStartTime'),
                      trainingEndTime=data.get('trainingEndTime'), fissionJobId=data.get('fissionJobId'))
        state = {'NEW':'waiting','PENDING':'waiting','WAITING':'waiting','QUEUEING':'waiting',
                 'RUNNING':'running','COMPLETED':'success','SUCCESS':'success','SUCCEEDED':'success',
                 'FINISHED':'success','FAILED':'failed','FAIL':'failed','STOPPED':'failed',
                 'STOPPING':'failed'}.get(status, 'unknown')
        revision = 'scheduler_' + status
        if state in ('running', 'success', 'failed'):
            failure = read_oss(config['code_oss_root'] + '/bootstrap/failure.json')
            if failure is not None:
                latest['failure'] = failure
                state, revision = 'failed', 'runtime_failure'
        if state == 'running':
            progress = read_oss(config['code_oss_root'] + '/bootstrap/download_progress.json')
            if progress is not None:
                latest['download_progress'] = progress
                age = datetime.datetime.now(datetime.timezone.utc).timestamp() - progress['observed_unix']
                latest['download_progress_age_seconds'] = round(age, 1)
                limit = 360 if progress.get('phase') == 'publish' else 180
                if progress.get('phase') in ('download', 'publish') and age > limit:
                    state, revision = 'unknown', 'download_progress_stale'
                    latest['attention'] = 'Download or publication progress heartbeat stale; inspect exact job.'
            downloads = read_oss(config['code_oss_root'] + '/bootstrap/downloads_complete.json')
            if downloads is not None:
                inspected = read_oss(config['data_oss_root'] + '/inspect.json')
                latest['processing_started'] = bool(inspected and inspected.get('input_rows', 0) > 0
                                                    and not inspected.get('expected_count_differences'))
                if latest['processing_started']:
                    latest['inspected_rows'] = inspected['input_rows']
        if state == 'success':
            latest['completion'] = read_oss(config['code_oss_root'] + '/bootstrap/complete.json')
            # Remote verifier completion is not planning acceptance; executor resumes.
    except Exception as exc:
        latest['query_error_type'] = type(exc).__name__
        state, revision = 'query_error', type(exc).__name__
    latest.update(state=state, evidence_revision=revision)
    temporary = ROOT / 'latest.tmp'
    temporary.write_text(json.dumps(latest, ensure_ascii=False, indent=2))
    temporary.replace(ROOT / 'latest.json')
    print(json.dumps({'tasks':[{'id':'job-' + str(job), 'state':state,
                              'evidence_revision':revision}], 'validation':'pending'}))


if __name__ == '__main__':
    main()
