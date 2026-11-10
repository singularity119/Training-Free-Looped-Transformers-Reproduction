#!/usr/bin/env python3
"""Submit one prepared Gate D job once; never upload, retry, or cancel a job."""
import argparse
import datetime
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def validate(config):
    if (config.get('gpu_type'), config.get('train_node_num'), config.get('quota_project')) != (
            'A100-8x-640G', 8, 'a100_agi_large_32'):
        raise ValueError('EXACT_EIGHT_A100_QUOTA32_REQUIRED')
    if not config.get('model_task_desc') or not 8 <= len(config.get('job_name', '')) <= 32:
        raise ValueError('DESCRIPTION_AND_VALID_NAME_REQUIRED')
    if os.environ.get('QUAKE_TRAIN_ENV') == 'pre':
        raise ValueError('UNEXPECTED_PREPRODUCTION_ENVIRONMENT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    root = args.bundle
    config = json.loads((root / 'submission.json').read_text())
    validate(config)
    if not args.submit:
        print(json.dumps(dict(status='PREVIEW_ONLY', job_name=config['job_name'],
            gpu_type=config['gpu_type'], train_node_num=8, quota_project=config['quota_project'])))
        return 0
    command = ['/Users/singularity/.local/bin/quakecmd', 'train']
    for key, value in config.items():
        command.extend(['--' + key, str(value)])
    write_new(root / 'submission_started.json', dict(command=command,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    child, receipt, failure = None, None, None
    errors = []
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        selector = selectors.DefaultSelector()
        selector.register(child.stdout, selectors.EVENT_READ)
        deadline, buffer = time.monotonic() + 180, ''
        decoder = json.JSONDecoder()
        while time.monotonic() < deadline and receipt is None:
            for key, _ in selector.select(timeout=1):
                chunk = os.read(key.fileobj.fileno(), 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    break
                buffer += chunk.decode(errors='replace')
                for index, char in enumerate(buffer):
                    if char != '{':
                        continue
                    try:
                        value = decoder.raw_decode(buffer[index:])[0]
                    except ValueError:
                        continue
                    if not isinstance(value, dict):
                        continue
                    if value.get('success') is False:
                        # Error prose can contain signed URLs or credentials; retain codes only.
                        error = {'success': False, 'errorCode': value.get('errorCode')}
                        if error not in errors:
                            errors.append(error)
                    data = value.get('data', value)
                    if isinstance(data, dict) and data.get('modelTrainingJobId') and data.get('trainingJobInfoUrl'):
                        if data.get('modelTaskName') != config['job_name']:
                            raise ValueError('RECEIPT_IDENTITY_MISMATCH')
                        keys = ('requirementId', 'modelTrainingJobId', 'modelTaskName', 'jobName',
                                'jobStatus', 'trainingStartTime', 'trainingEndTime', 'fissionJobId',
                                'jobViewUrl', 'trainingJobInfoUrl')
                        receipt = {name: data.get(name) for name in keys}
                        write_new(root / 'receipt.json', receipt)
                        print(json.dumps(receipt, ensure_ascii=False), flush=True)
                        break
            if child.poll() is not None and not selector.get_map():
                break
        selector.close()
    except BaseException as exc:
        failure = type(exc).__name__
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        write_new(root / 'client_exit.json', dict(exit_code=child.returncode if child else None,
            receipt_observed=receipt is not None, local_waiter_stopped=True,
            cloud_cancel_called=False, exception_type=failure))
        if receipt is None:
            write_new(root / 'submission_error.json', dict(receipt_observed=False, errors=errors,
                exception_type=failure, retry_permitted_without_lookup=False))
    if receipt is None:
        print(json.dumps(dict(submission_receipt=False, errors=errors,
                              retry_permitted_without_lookup=False)))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
