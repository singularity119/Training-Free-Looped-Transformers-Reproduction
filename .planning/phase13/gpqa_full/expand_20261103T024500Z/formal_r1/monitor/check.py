"""One bounded read-only query for the exact active Gate C attempt."""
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
        raise RuntimeError('artifact_query_failed')
    return json.JSONDecoder().raw_decode(result.stdout.lstrip())[0]


def main():
    manifest = json.loads((ROOT / 'active.json').read_text())
    receipt = json.loads(Path(manifest['receipt']).read_text())
    receipt = receipt.get('data', receipt)
    job = receipt['modelTrainingJobId']
    latest = {'job_id': job, 'attempt': manifest['attempt'],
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
            latest['nodes'] = []
            for node in range(2):
                prefix = manifest['oss_root'] + '/node-' + str(node)
                info = {'node_index': node}
                for rel in ('multinode/failure.json', 'bootstrap/failure.json'):
                    failure = read_oss(prefix + '/' + rel)
                    if failure is not None:
                        info['failure'] = failure
                        state, revision = 'failed', 'node_' + str(node) + '_runtime_failure'
                if state == 'success':
                    info['completion'] = read_oss(prefix + '/attempt_complete.json')
                latest['nodes'].append(info)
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
