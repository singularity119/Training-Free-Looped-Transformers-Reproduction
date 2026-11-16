"""Fake-only observer checks; no cloud requests and no Codex messages."""
import importlib.util
import io
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("p132_watch", Path(__file__).parents[1] /
                                            "scripts/loopscope/phase13_2/watch_attempt.py")
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


def prepare(root):
    (root / "receipt.json").write_text(json.dumps({"modelTrainingJobId": 123,
        "trainingJobInfoUrl": "https://unused.invalid/query?secret=DO_NOT_RECORD",
        "jobViewUrl": "https://unused.invalid/view/123"}))
    (root / "submission_started.json").write_text(json.dumps({"started_unix": 100, "deadline_unix": 1600}))


def test_healthy_silent_then_deadline_once_and_ack(tmp_path):
    prepare(tmp_path)
    sent, queried, now = [], [], [101]
    def check(receipt):
        queried.append(1)
        return {"id": "123", "status": "RUNNING"}
    def notify(message):
        sent.append(message)
        persisted = json.loads((tmp_path / "watch-state.json").read_text())
        assert persisted["observation_paused"]
        assert persisted["outbox"]["123_DEADLINE_25MIN"]["status"] == "delivery_unknown"
        return {"status": "queued_unconfirmed", "warning": True, "exit_code": 0}
    instance = watch.Watch(tmp_path, check, notify, lambda: now[0])
    instance.tick()
    assert not sent
    now[0] = 1601
    instance.tick()
    instance.tick()
    assert len(sent) == 1 and len(queried) == 2
    assert "secret" not in sent[0]
    assert "DO_NOT_RECORD" not in (tmp_path / "watch-state.json").read_text()
    restarted = watch.Watch(tmp_path, check, notify, lambda: now[0])
    restarted.tick()
    assert len(sent) == 1 and len(queried) == 2
    (tmp_path / "ack-123_DEADLINE_25MIN").touch()
    assert not restarted.tick()
    assert restarted.state["outbox"]["123_DEADLINE_25MIN"]["status"] == "agent_acknowledged"


def test_three_query_errors_and_terminal_each_notify_once(tmp_path):
    prepare(tmp_path)
    sent = []
    def fail(receipt):
        raise RuntimeError("DO_NOT_RECORD secret url")
    instance = watch.Watch(tmp_path, fail, lambda message: sent.append(message) or
                          {"status": "delivery_unknown"}, lambda: 101)
    instance.tick()
    instance.tick()
    assert not sent
    instance.tick()
    instance.tick()
    assert len(sent) == 1 and instance.state["event_id"] == "123_QUERY_ERRORS"
    assert "DO_NOT_RECORD" not in (tmp_path / "watch-state.json").read_text()
    second = tmp_path / "second"
    second.mkdir()
    prepare(second)
    terminal = watch.Watch(second, lambda receipt: {"id": "123", "status": "SUCCESS"},
                           lambda message: sent.append(message) or {"status": "queued_unconfirmed"}, lambda: 101)
    terminal.tick()
    terminal.tick()
    assert len(sent) == 2 and terminal.state["result_validation"] == "pending_executor_validation"


def test_single_instance_lock(tmp_path):
    first = watch.lock_root(tmp_path)
    assert first is not None
    assert watch.lock_root(tmp_path) is None
    first.close()
    second = watch.lock_root(tmp_path)
    assert second is not None
    second.close()


def test_query_bounded_post_and_identity(monkeypatch):
    receipt = {"modelTrainingJobId": 123, "trainingJobInfoUrl": "https://unused.invalid/query"}
    identity = [123]
    def open_fake(request, timeout):
        assert request.method == "POST" and request.data == b"" and timeout == 10
        return io.StringIO(json.dumps({"success": True, "data": {
            "modelTrainingJobId": identity[0], "jobStatus": "RUNNING"}}))
    monkeypatch.setattr(watch.urllib.request, "urlopen", open_fake)
    assert watch.query(receipt) == {"id": "123", "status": "RUNNING"}
    identity[0] = 124
    with pytest.raises(ValueError, match="task_identity_mismatch"):
        watch.query(receipt)
