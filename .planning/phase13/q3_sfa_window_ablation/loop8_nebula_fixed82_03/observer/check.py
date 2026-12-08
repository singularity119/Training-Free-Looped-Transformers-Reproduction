"""Poll the exact Nebula submission without retaining raw CLI responses."""
import json
from pathlib import Path
import subprocess
import sys

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory.parents[2] / 'sfa_round1_20261118/nebula/code'))
from check_nebula import CLI, FAIL, RUN, SUCCESS, WAIT, now, platform, save


def list_status(receipt):
    output = subprocess.run([
        str(CLI), 'task', 'list', '--nebula_project', receipt['project'],
        '--job_name', receipt['job_name'], '--output', 'json', '--silent',
    ], capture_output=True, timeout=12, check=True)
    matches = [row for row in json.loads(output.stdout)
               if row['task_id'] == receipt['task_id'] and row['job_name'] == receipt['job_name']]
    if len(matches) != 1:
        raise ValueError('receipt_mismatch')
    status = matches[0]['status'].upper()
    states = {**dict.fromkeys(WAIT, 'waiting'), **dict.fromkeys(RUN, 'running'),
              **dict.fromkeys(SUCCESS, 'success'), **dict.fromkeys(FAIL, 'failed')}
    return dict(state=states[status], task_status=status, source='task_list')


receipt = json.loads((directory.parent / 'receipt.json').read_text())
try:
    status = list_status(receipt)
except (subprocess.SubprocessError, ValueError, KeyError, TypeError, OSError) as first:
    try:
        status = dict(platform(receipt), source='task_get')
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError, OSError, RuntimeError) as second:
        status = dict(state='query_error', list_error=type(first).__name__, detail_error=type(second).__name__)

save(directory / 'platform.json', dict(status, task_id=receipt['task_id'], observed_at=now()))
print(json.dumps({'tasks': [{'id': receipt['task_id'], 'state': status['state']}]}))
