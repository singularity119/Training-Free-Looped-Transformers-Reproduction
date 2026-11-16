import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase13_2/watch_acquisition.py"
SPEC = importlib.util.spec_from_file_location("watch_acquisition", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class WatchAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        jobs = []
        for policy, identity in (("native", "101"), ("fused", "102")):
            root = self.root / policy
            root.mkdir()
            (root / "receipt.json").write_text(json.dumps({"modelTrainingJobId": identity,
                                                           "trainingJobInfoUrl": "never-called"}))
            (root / "submission_started.json").write_text(json.dumps({"deadline_unix": 1000}))
            jobs.append(dict(root=str(root), policy=policy, attempt="a1"))
        (self.root / "manifest.json").write_text(json.dumps({"jobs": jobs, "submission_complete": True}))
        self.status = {"101": "NEW", "102": "RUNNING"}
        self.calls, self.messages = [], []
        self.now = 100

    def checker(self, receipt):
        identity = receipt["modelTrainingJobId"]
        self.calls.append(identity)
        value = self.status[identity]
        if isinstance(value, Exception):
            raise value
        return {"id": identity, "status": value}

    def notifier(self, message):
        self.messages.append(message)
        return {"status": "queued_unconfirmed", "warning": True, "exit_code": 0}

    def watch(self):
        return MODULE.Watch(self.root, self.checker, self.notifier, lambda: self.now)

    def test_healthy_all_success_and_ack(self):
        watch = self.watch()
        watch.tick()
        self.assertFalse(self.messages)
        self.status["101"] = "FINISHED"
        watch.tick()
        self.assertFalse(self.messages)
        self.status["102"] = "FINISHED"
        watch.tick()
        self.assertEqual(len(self.messages), 1)
        self.assertTrue(watch.state["observation_paused"])
        self.assertEqual(watch.state["stop_reason"], "ALL_SUCCESS")
        calls = len(self.calls)
        watch.tick()
        self.assertEqual(len(self.calls), calls)
        event_id = watch.state["event_id"]
        (self.root / ("ack-" + event_id)).touch()
        self.assertFalse(watch.tick())
        self.assertFalse(watch.state["active"])
        self.assertEqual(watch.state["outbox"][event_id]["status"], "agent_acknowledged")

    def test_any_failure_pauses_collection(self):
        self.status["102"] = "FAILED"
        watch = self.watch()
        watch.tick()
        self.assertEqual(watch.state["event_id"], "102_FAILED")
        self.assertEqual(watch.state["jobs"]["101"]["last_success"]["status"], "NEW")
        self.assertEqual(len(self.messages), 1)

    def test_deadline_and_query_errors_are_distinct(self):
        watch = self.watch()
        watch.tick()
        self.status["101"] = TimeoutError()
        watch.tick()
        watch.tick()
        self.assertFalse(self.messages)
        watch.tick()
        self.assertEqual(watch.state["event_id"], "101_QUERY_ERRORS")
        self.assertEqual(watch.state["jobs"]["101"]["last_success"]["status"], "NEW")

    def test_absolute_deadline_without_25minute_assumption(self):
        self.now = 1001
        self.status["101"] = "FINISHED"
        watch = self.watch()
        watch.tick()
        self.assertEqual(watch.state["event_id"], "102_DEADLINE")

    def test_restart_does_not_repeat_notification(self):
        self.status["101"] = "STOPPED"
        self.watch().tick()
        watch = self.watch()
        watch.tick()
        self.assertEqual(len(self.messages), 1)
        self.assertEqual(watch.state["event_id"], "101_STOPPED")

    def test_partial_submission_reloads_without_early_completion(self):
        path = self.root / "manifest.json"
        full = json.loads(path.read_text())
        path.write_text(json.dumps({"jobs": full["jobs"][:1], "submission_complete": False}))
        self.status["101"] = "FINISHED"
        watch = self.watch()
        watch.tick()
        self.assertFalse(self.messages)
        self.assertEqual(self.calls, ["101"])
        path.write_text(json.dumps(full))
        watch.tick()
        self.assertEqual(watch.state["active_job_ids"], ["101", "102"])
        self.assertFalse(self.messages)
        self.status["102"] = "FINISHED"
        watch.tick()
        self.assertEqual(watch.state["stop_reason"], "ALL_SUCCESS")


if __name__ == "__main__":
    unittest.main()
