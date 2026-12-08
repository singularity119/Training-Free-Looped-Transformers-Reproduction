import argparse
import importlib.util
from pathlib import Path
import unittest
import json
import tempfile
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

    def test_two_node_platform_leaders(self):
        for rank in range(16):
            env = dict(RANK=str(rank), LOCAL_RANK=str(rank % 8), WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            self.assertEqual(entry.node_binding(env, 16), (rank // 8, rank in (0, 8)))
        with self.assertRaises(ValueError):
            entry.node_binding(dict(RANK="1", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8"), 16)
        self.assertEqual(entry.node_binding({}, 8), (0, True))

    def test_independent_workers_drop_distributed_environment(self):
        env = entry.worker_environment(dict(RANK="8", LOCAL_RANK="0", WORLD_SIZE="16",
            LOCAL_WORLD_SIZE="8", MASTER_ADDR="host", TORCHELASTIC_RUN_ID="run", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"), "3", 16, 1)
        self.assertEqual(env["G4_ALLOCATED_GPUS"], "16")
        self.assertEqual(env["G4_PLATFORM_RANK"], "8")
        self.assertEqual(env["G4_NODE_INDEX"], "1")
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "TORCHELASTIC_RUN_ID"):
            self.assertNotIn(key, env)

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

    def test_global_worker_indices_and_shared_admission(self):
        args = argparse.Namespace(checkpoint=Path("/model"), model="e4b", allocated_gpus=16,
            attempt_dir=Path("/attempt"), prior_root=[])
        indices = []
        for node in (0, 1):
            for local in range(8):
                command = entry.worker_command(Path("/bundle"), args, mode="full", index=node*8+local,
                    output_dir=Path(f"/attempt/node-{node}/workers/{node*8+local}"))
                self.assertEqual(command[command.index("--worker-count")+1], "16")
                self.assertEqual(command[-2:], ["--prior-root", "/attempt/node-0/admission"])
                indices.append(int(command[command.index("--worker-index")+1]))
        self.assertEqual(indices, list(range(16)))

    def test_shared_admission_barrier_success_and_peer_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            admission, status = root / "admission.json", root / "status.json"
            with patch.object(entry.time, "time", return_value=1000):
                status.write_text(json.dumps({"exit_code": 1}))
                with self.assertRaisesRegex(RuntimeError, "node zero failed"):
                    entry.wait_for_admission(admission, status, 2000)
                admission.write_text(json.dumps({"status": "ADMISSION_COMPLETE"}))
                self.assertEqual(entry.wait_for_admission(admission, status, 2000)["status"], "ADMISSION_COMPLETE")
                with self.assertRaises(TimeoutError):
                    entry.wait_for_admission(admission, status, 1000)


if __name__ == "__main__":
    unittest.main()
