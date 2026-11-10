#!/usr/bin/env python3
"""Bounded metadata-only checker for the single Gate D script observer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
from pathlib import Path
import subprocess
import urllib.request


STATUS = {**dict.fromkeys(('NEW', 'PENDING', 'WAITING', 'QUEUEING'), 'waiting'),
          'RUNNING': 'running',
          **dict.fromkeys(('COMPLETED', 'SUCCESS', 'SUCCEEDED', 'FINISHED'), 'success'),
          **dict.fromkeys(('FAILED', 'FAIL', 'STOPPED', 'CANCELED', 'CANCELLED', 'TIMEOUT'), 'failed'),
          'STOPPING': 'running'}


def read_oss(uri):
    result = subprocess.run(['/Users/singularity/.local/bin/ossutil', 'cat', uri,
        '--endpoint', 'oss-cn-zhangjiakou.aliyuncs.com', '--retry-times', '0',
        '--connect-timeout', '5', '--read-timeout', '15'],
        capture_output=True, text=True, timeout=20)
    if result.returncode:
        if 'NoSuchKey' in result.stdout + result.stderr:
            return None
        raise RuntimeError('ARTIFACT_QUERY_FAILED')
    return json.JSONDecoder().raw_decode(result.stdout.lstrip())[0]


def check(task):
    receipt = json.loads(Path(task['receipt']).read_text())
    receipt = receipt.get('data', receipt)
    job = receipt['modelTrainingJobId']
    latest = dict(job_id=job, group=task.get('group'), attempt=task.get('attempt'),
                  state='query_error', evidence_revision='platform_query_error')
    try:
        request = urllib.request.Request(receipt['trainingJobInfoUrl'], data=b'', method='POST')
        with urllib.request.urlopen(request, timeout=20) as response:
            reply = json.load(response)
        data = reply['data']
        if (not reply.get('success') or data['modelTrainingJobId'] != job
                or data['modelTaskName'] != receipt['modelTaskName']):
            raise ValueError('PLATFORM_IDENTITY_MISMATCH')
        status = data['jobStatus'].strip().upper()
        latest.update(platform_status=status, state=STATUS.get(status, 'unknown'),
            evidence_revision='scheduler_' + status,
            trainingStartTime=data.get('trainingStartTime'), trainingEndTime=data.get('trainingEndTime'),
            fissionJobId=data.get('fissionJobId'))
    except Exception as exc:
        latest['query_error_type'] = type(exc).__name__
        return latest
    if latest['state'] in ('running', 'success', 'failed'):
        try:
            root = task['oss_root'].rstrip('/')
            failure = read_oss(root + '/bootstrap/failure.json')
            if failure is not None:
                latest['failure'] = {key: failure.get(key) for key in
                                     ('exception', 'exception_type', 'exit_code', 'elapsed_seconds')}
                latest.update(state='failed', evidence_revision='runtime_failure')
            if latest['state'] == 'success':
                done = read_oss(root + '/output/global_coverage.json')
                # Never return arbitrary artifact fields, raw text, or per-item correctness.
                latest['completion'] = None if done is None else {key: done.get(key) for key in
                    ('status', 'group', 'group_id', 'valid', 'expected', 'completed',
                     'elapsed_seconds', 'allocated_gpu_hours', 'target_gold_loaded')}
        except Exception as exc:
            latest['artifact_query_error_type'] = type(exc).__name__
            # Preserve scheduler failure even when its optional evidence cannot be read.
            if latest['state'] != 'failed':
                latest.update(state='query_error', evidence_revision='artifact_query_error')
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.active.read_text())
    tasks = manifest['tasks']
    if not tasks or len(tasks) > 3:
        raise ValueError('ONE_TO_THREE_ACTIVE_TASKS_REQUIRED')
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(check, tasks))
    jobs = [str(row['job_id']) for row in results]
    if len(set(jobs)) != len(jobs):
        raise ValueError('DUPLICATE_JOB_ID')
    latest = dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  tasks=results, result_validation_pending=True)
    temporary = args.active.parent / 'latest.tmp'
    temporary.write_text(json.dumps(latest, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(args.active.parent / 'latest.json')
    print(json.dumps(dict(tasks=[dict(id='job-' + str(row['job_id']), state=row['state'],
        evidence_revision=row['evidence_revision']) for row in results], validation='pending')))


if __name__ == '__main__':
    main()
