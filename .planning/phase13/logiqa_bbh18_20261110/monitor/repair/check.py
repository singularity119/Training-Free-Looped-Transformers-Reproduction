"""One bounded, exact-job status check. No gold, submission, retry, or scoring."""
import concurrent.futures
import datetime
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent


def read_oss(uri):
    result = subprocess.run(['/Users/singularity/.local/bin/ossutil', 'cat', uri, '--quiet',
        '--endpoint', 'oss-cn-zhangjiakou.aliyuncs.com', '--retry-times', '0',
        '--connect-timeout', '5', '--read-timeout', '15'], capture_output=True, timeout=22)
    if result.returncode:
        if b'NoSuchKey' in result.stdout + result.stderr:
            return None
        raise RuntimeError('artifact_query_failed')
    return json.loads(result.stdout)


def main():
    active = json.loads((ROOT / 'active.json').read_text())
    receipt = json.loads(Path(active['receipt']).read_text())
    job = receipt['modelTrainingJobId']
    latest = dict(job_id=job, attempt=active['attempt'],
                  observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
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
        state = {'NEW':'waiting', 'PENDING':'waiting', 'WAITING':'waiting', 'QUEUEING':'waiting',
                 'RUNNING':'running', 'COMPLETED':'success', 'SUCCESS':'success', 'SUCCEEDED':'success',
                 'FINISHED':'success', 'FAILED':'failed', 'FAIL':'failed', 'STOPPED':'failed',
                 'STOPPING':'failed'}.get(status, 'unknown')
        revision = 'scheduler_' + status
        if state in ('running', 'success', 'failed'):
            names = [f'bootstrap/node-{n}/failure.json' for n in (0,1)]
            names += [f'output/node-{n}/failure.json' for n in (0,1)]
            names += [f'output/node-{n}/complete.json' for n in (0,1)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                values = list(pool.map(read_oss, [active['oss_root']+'/'+n for n in names]))
            latest['artifacts'] = dict(zip(names, values))
            if any(values[:4]):
                state, revision = 'failed', 'runtime_failure'
            if active.get('recovery_wait_node') == 1 and status == 'FAILED':
                # Confirmed incident: master failed while worker node remains productive.
                # Preserve its assigned work; do not infer that FAILED freed all GPUs.
                if values[1] or values[3]:
                    state, revision = 'failed', 'surviving_node_failure'
                elif values[5]:
                    state, revision = 'success', 'surviving_node_complete_needs_missing_retry'
                else:
                    state, revision = 'running', 'known_master_failure_waiting_surviving_node'
                latest['recovery_wait_node'] = 1
        # SUCCESS wakes the executor for actual coverage verification; never calls it validated.
    except Exception as exc:
        latest['query_error_type'] = type(exc).__name__
        state, revision = 'query_error', type(exc).__name__
    latest.update(state=state, evidence_revision=revision)
    temp = ROOT / 'latest.tmp'
    temp.write_text(json.dumps(latest, ensure_ascii=False, indent=2))
    temp.replace(ROOT / 'latest.json')
    print(json.dumps({'tasks':[{'id':'job-'+str(job), 'state':state,
                              'evidence_revision':revision}], 'validation':'pending'}))


if __name__ == '__main__':
    main()
