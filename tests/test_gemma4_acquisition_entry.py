import argparse
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/loopscope/gemma4_extension/acquisition_entry.py"
SPEC = importlib.util.spec_from_file_location("acquisition_entry", SCRIPT)
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


class AcquisitionEntryTests(unittest.TestCase):
    def test_visibility_preserves_platform_mapping(self):
        devices = entry.gpu_devices({"CUDA_VISIBLE_DEVICES": "7,5,3,1,6,4,2,0"}, 8)
        self.assertEqual(devices[0], "7")
        env = entry.worker_environment({"CUDA_VISIBLE_DEVICES": ",".join(devices)}, devices[3])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["G4_PLATFORM_CUDA_VISIBLE_DEVICES"], "7,5,3,1,6,4,2,0")
        self.assertEqual(entry.gpu_devices({}, 8), list(map(str, range(8))))
        with self.assertRaises(RuntimeError):
            entry.gpu_devices({}, 1)
        with self.assertRaises(RuntimeError):
            entry.gpu_devices({"CUDA_VISIBLE_DEVICES": "0,1"}, 8)

    def test_platform_ranks(self):
        self.assertEqual(entry.platform_ranks({"RANK": "0", "LOCAL_RANK": "0"}),
                         {"RANK": 0, "LOCAL_RANK": 0})
        self.assertTrue(any(x > 0 for x in entry.platform_ranks({"RANK": "1"}).values()))

    def test_deadline_not_bounded_by_old_preflight_25_minutes(self):
        self.assertEqual(entry.remaining_timeout(40000, 1000), 38995)
        self.assertEqual(entry.remaining_timeout(40000, 1000, 1770), 1770)
        self.assertEqual(entry.remaining_timeout(1004, 1000), 0)
        with self.assertRaises(ValueError):
            entry.remaining_timeout(float("inf"), 1000)

    def test_full_workers_inherit_admission_and_resume_roots(self):
        args = argparse.Namespace(checkpoint=Path("/model"), model="e4b",
                                  attempt_dir=Path("/attempt"), prior_root=[Path("/previous")])
        command = entry.worker_command(Path("/bundle"), args, mode="full", index=3,
                                       output_dir=Path("/attempt/workers/3"))
        self.assertIn("/bundle/scripts/loopscope/gemma4_extension/acquisition.py", command)
        self.assertEqual(command[command.index("--worker-index") + 1], "3")
        self.assertEqual(command[command.index("--worker-count") + 1], "8")
        self.assertEqual(command[command.index("--model") + 1], "e4b")
        self.assertNotIn("--attention-backend", command)
        self.assertEqual(command[-4:], ["--prior-root", "/previous", "--prior-root", "/attempt/admission"])
        admission = entry.worker_command(Path("/bundle"), args, mode="admission", index=0,
                                         output_dir=Path("/attempt/admission"))
        self.assertEqual(admission[-2:], ["--prior-root", "/previous"])
        self.assertNotIn("/attempt/admission", admission[admission.index("--prior-root"):])

    def test_failed_shard_does_not_stop_healthy_peers(self):
        failed = Mock()
        failed.poll.return_value = 1
        healthy = Mock()
        healthy.poll.side_effect = [None, 0]
        supervisor = entry.Supervisor(Path("/attempt"), 40000)
        with patch.object(entry.time, "time", return_value=1000), patch.object(entry.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "finished with failures"):
                supervisor.wait_all([failed, healthy])
        self.assertEqual(healthy.poll.call_count, 2)
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
