"""POSIX mechanical monitor. Standard library only; never submits cloud jobs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

SAFE = re.compile(r'^[A-Za-z0-9_.:-]{1,128}$')
STATES = {'waiting', 'running', 'success', 'failed', 'query_error', 'unknown'}


def save(path, data):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def lock_root(root):
    lock = (root / 'watch.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def check(config):
    result = subprocess.run(config['checker'], capture_output=True,
                            timeout=config.get('check_timeout_seconds', 100))
    if result.returncode:
        raise ValueError('checker_failed')
    data = json.loads(result.stdout)
    rows = data['tasks']
    if not rows or not isinstance(rows, list):
        raise ValueError('empty_tasks')
    clean, ids = [], set()
    for row in rows:
        identity = row['id']
        revision = row.get('evidence_revision', '0')
        if (not isinstance(identity, str) or not SAFE.fullmatch(identity)
                or identity in ids or row['state'] not in STATES
                or not isinstance(revision, str) or not SAFE.fullmatch(revision)):
            raise ValueError('invalid_task')
        ids.add(identity)
        clean.append(dict(id=identity, state=row['state'], evidence_revision=revision))
    validation = data.get('validation', 'pending')
    if validation not in {'pending', 'validated', 'invalid'}:
        raise ValueError('invalid_validation')
    return {'tasks': clean, 'validation': validation}


def send(config, message):
    try:
        r = subprocess.run([config['codex'], 'queue', '--thread', config['thread_id'],
                            '--message', message, '--resume'], capture_output=True, timeout=60)
        # Do not persist CLI text: it may contain secrets or command echoes.
        if r.returncode != 0:
            return 'delivery_unknown'
        if b'warning' in (r.stdout + r.stderr).lower():
            return 'queued_resume_unconfirmed'
        return 'queued_agent_unconfirmed'
    except (FileNotFoundError, PermissionError):
        return 'not_started'
    except Exception:
        return 'delivery_unknown'


class Watch:
    def __init__(self, root, config, checker=check, notifier=send):
        self.root, self.c, self.checker, self.notifier = root, config, checker, notifier
        p = root / 'watch-state.json'
        # Corrupt existing state is not silently reset: that could duplicate notifications.
        self.s = json.loads(p.read_text()) if p.exists() else {}
        self.s.setdefault('outbox', {})
        self.s.setdefault('query_errors', {})
        self.s.pop('stop_reason', None)
        self.s.update(pid=os.getpid(), active=True)
        self.persist()

    def persist(self):
        save(self.root / 'watch-state.json', self.s)

    def event(self, key, now):
        eid = key.replace(':', '_')
        box = self.s['outbox']
        if (self.root / ('ack-' + eid)).exists() and eid in box:
            box[eid]['status'] = 'agent_acknowledged'
            return
        prior = box.get(eid)
        if prior and (prior['status'] != 'not_started' or prior['attempts'] >= 3
                      or now < prior['retry_after']):
            return
        attempt = prior['attempts'] + 1 if prior else 1
        # Intention is durable before side effect; crash here requires reconciliation.
        box[eid] = dict(event=key, status='delivery_unknown', attempts=attempt,
                        attempted_at=now)
        self.persist()
        message = (f'脚本监控事件 {key}；事件 ID {eid}。请读取 '
                   f'{self.root}/watch-state.json 及本目录脱敏证据。'
                   '核实后按已有用户授权处理；勿因查询故障直接重提。'
                   f'收到后创建空文件 {self.root}/ack-{eid} 确认接收。')
        message += ('\nGate A / Phase14；executor=01a1a6b2-475f-7731-a005-b285732e5e9d；'
                    'planning=01a1a694-bf18-72c1-b457-800c1c80cf38。'
                    '核实并确认事件后停止此observer；成功则独立回读聚合成品，失败则按既有handoff诊断和fresh修复。'
                    '不读取题文/gold、不训练、不进入B。监控本身不重提。')
        try:
            status = self.notifier(self.c, message)
        except Exception:
            status = 'delivery_unknown'
        if status not in {'queued_agent_unconfirmed', 'queued_resume_unconfirmed',
                          'not_started', 'delivery_unknown'}:
            status = 'delivery_unknown'
        box[eid].update(status=status, retry_after=now + min(3600, 60 * 2 ** attempt))
        self.persist()
        if status != 'queued_agent_unconfirmed':
            save(self.root / 'notification_attention.json', {'event_id': eid, 'status': status,
                 'action': 'reconcile_delivery_and_resume_without_duplicate_enqueue'})

    def tick(self):
        now = time.time()
        self.s['last_poll_at'] = now
        for eid, item in self.s['outbox'].items():
            if (self.root / ('ack-' + eid)).exists():
                item['status'] = 'agent_acknowledged'
        try:
            data = self.checker(self.c)
        except Exception as error:
            count = self.s.get('checker_errors', 0) + 1
            self.s.update(checker_errors=count, last_error_type=type(error).__name__)
            with (self.root / 'history.jsonl').open('a') as f:
                f.write(json.dumps({'at': now, 'checker_error': type(error).__name__, 'consecutive': count}) + '\n')
            if count >= self.c.get('query_error_threshold', 3):
                self.event('checker_unavailable', now)
            self.persist()
            return True
        self.s['checker_errors'] = 0
        self.s['tasks'] = data['tasks']
        self.s['validation'] = data['validation']
        counts = self.s['query_errors']
        for row in data['tasks']:
            identity, status = row['id'], row['state']
            counts[identity] = counts.get(identity, 0) + 1 if status == 'query_error' else 0
            if status != 'query_error':
                self.s['last_successful_query_at'] = now
            if status in {'failed', 'unknown'} or (status == 'query_error' and
                    counts[identity] >= self.c.get('query_error_threshold', 3)):
                self.event(f'{identity}:{status}:{row["evidence_revision"]}', now)
        with (self.root / 'history.jsonl').open('a') as f:
            f.write(json.dumps({'at': now, **data}) + '\n')
        if all(row['state'] == 'success' for row in data['tasks']):
            group = '_'.join(sorted(r['id'] for r in data['tasks']))
            if self.c['completion'] == 'validate' and data['validation'] == 'invalid':
                self.event('validation_failed:' + group, now)
            elif self.c['completion'] == 'stop_pending' or data['validation'] == 'validated':
                reason = ('result_validation_pending' if self.c['completion'] == 'stop_pending'
                          else 'artifacts_validated')
                self.s['completion_result'] = reason
                if self.c.get('notify_completion', False):
                    self.event('completion:' + group, now)
                unresolved = any(x['status'] != 'agent_acknowledged' for x in self.s['outbox'].values())
                if not unresolved:
                    self.s.update(active=False, stop_reason=reason)
        self.persist()
        return self.s['active']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    config_path = args.config.resolve()
    root = config_path.parent
    lock = lock_root(root)
    if lock is None:
        return
    try:
        c = json.loads(config_path.read_text())
        uuid.UUID(c['thread_id'])
        assert c['completion'] in {'stop_pending', 'validate'}
        assert isinstance(c['checker'], list) and c['checker'] and all(isinstance(x, str) for x in c['checker'])
        assert Path(c['checker'][0]).is_absolute() and Path(c['codex']).is_absolute()
        assert c['interval_seconds'] > 0 and c.get('query_error_threshold', 3) > 0
        assert c.get('check_timeout_seconds', 100) > 0
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        w = Watch(root, c)
        while not stop.is_set():
            active = w.tick()
            if not active or args.once:
                break
            if (c.get('startup_recovery_interval_seconds') == c['interval_seconds']
                    and (root / 'latest.json').exists()):
                observed = json.loads((root / 'latest.json').read_text())
                if observed.get('processing_started'):
                    c['interval_seconds'] = c['full_processing_interval_seconds']
                    save(config_path, c)
                    save(root / 'interval_transition.json', {
                        'at': time.time(), 'job_id': observed['job_id'],
                        'from_seconds': c['startup_recovery_interval_seconds'],
                        'to_seconds': c['interval_seconds'],
                        'evidence': 'downloads_complete and completed inspect with real row counts',
                        'inspected_rows': observed['inspected_rows']})
            stop.wait(c['interval_seconds'])
        w.s['active'] = False
        w.s.setdefault('stop_reason', 'single_check' if args.once else 'user_stopped')
        w.persist()
    except Exception as error:
        # No raw exceptions, URLs, responses or command arguments in logs.
        save(root / 'watch-fatal.json', {'error_type': type(error).__name__, 'at': time.time()})
        raise SystemExit(1)
    finally:
        lock.close()


if __name__ == '__main__':
    main()

