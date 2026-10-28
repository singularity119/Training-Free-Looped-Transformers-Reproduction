"""Experimental packing transport and sampled headroom failure behavior, no GPU."""
import argparse
import contextlib
import importlib.util
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/loopscope"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("followup_launch_packing_test", SCRIPTS / "phase12_followup_launch.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def plan():
    return {"schema": "loopscope.phase12.followup.packing.v1", "status": "PREPARED_UNMEASURED",
        "authority": "direct_user_prepare_only_20261029", "packing": 2, "total_cards": 8,
        "per_process_memory_fraction": .35, "total_allocator_fraction": .70,
        "minimum_whole_card_headroom_fraction": .20,
        "allocator_config": "backend:native,expandable_segments:True",
        "allocator_settings_verification": "REQUESTED_UNVERIFIED", "speedup": "UNMEASURED",
        "whole_card_headroom_status": "UNMEASURED",
        "submission_authorized": False}


class FakeProcess:
    def __init__(self, finished=False):
        self.code = 0 if finished else None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = -15

    def kill(self):
        self.killed = True
        self.code = -9

    def wait(self, timeout=None):
        return self.code


class FollowupLaunchPackingTests(unittest.TestCase):
    def args(self, directory):
        path = Path(directory)
        plan_file = path / "packing_plan.json"
        plan_file.write_text(json.dumps(plan()))
        return argparse.Namespace(inference_dir=path / "inference", model_dir=path / "model",
            output_dir=path / "runs", total_gpus=8, packing=2, packing_plan=plan_file,
            source_commit="prepared-source", selection_file=path / "selection.json",
            preflight_specs=None, timeout_seconds=604800)

    def devices(self):
        return [{"uuid": "GPU-%d" % rank, "name": "NVIDIA H20", "memory_mib": 97871} for rank in range(8)]

    def samples(self, used=10000):
        return [{"uuid": item["uuid"], "memory_used_mib": used, "memory_total_mib": 97871,
                 "utilization_gpu_percent": 100} for item in self.devices()]

    def environment(self):
        return {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8", "RANK": "0", "LOCAL_RANK": "0"}

    def test_plan_is_required_for_packing_two_and_does_not_modify_packing_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args(temporary)
            self.assertEqual(launcher.packing_plan(args)["speedup"], "UNMEASURED")
            args.packing_plan = None
            with self.assertRaisesRegex(ValueError, "explicit"):
                launcher.packing_plan(args)
            args.packing = 1
            self.assertIsNone(launcher.packing_plan(args))
            args.packing_plan = Path("unused.json")
            with self.assertRaisesRegex(ValueError, "existing allocator"):
                launcher.packing_plan(args)

    def test_sixteen_children_get_exact_plan_and_allocator_environment(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            args = self.args(temporary)
            with mock.patch.dict(launcher.os.environ, self.environment(), clear=True), \
                    mock.patch.object(launcher, "node_devices", return_value=self.devices()), \
                    mock.patch.object(launcher, "sample_devices", return_value=self.samples()), \
                    mock.patch.object(launcher.subprocess, "Popen", side_effect=lambda *a, **k: FakeProcess(True)) as popen:
                launcher.launch(args)
            self.assertEqual(popen.call_count, 16)
            assigned = {}
            for call in popen.call_args_list:
                command, environment = call.args[0], call.kwargs["env"]
                self.assertEqual(command[command.index("--packing-plan") + 1], str(args.packing_plan))
                self.assertEqual(command[command.index("--world-size") + 1], "8")
                self.assertEqual(command[command.index("--packing") + 1], "2")
                self.assertEqual(environment["PYTORCH_CUDA_ALLOC_CONF"], plan()["allocator_config"])
                self.assertNotIn("WORLD_SIZE", environment)
                assigned.setdefault(environment["CUDA_VISIBLE_DEVICES"], []).append(environment["PHASE12_WORKER_SLOT"])
            self.assertEqual(set(assigned), {item["uuid"] for item in self.devices()})
            self.assertTrue(all(sorted(slots) == ["0", "1"] for slots in assigned.values()))
            summary = json.loads((args.output_dir / "node-00/complete.json").read_text())
            self.assertEqual(summary["physical_cards"], 8)
            self.assertEqual(summary["sampling_interval_seconds"], 10)
            self.assertEqual(summary["packing_speedup"], "UNMEASURED")
            self.assertFalse(summary["continuous_peak_verified"])

    def test_initial_headroom_breach_starts_no_worker_and_closes_evidence(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            args = self.args(temporary)
            with mock.patch.dict(launcher.os.environ, self.environment(), clear=True), \
                    mock.patch.object(launcher, "node_devices", return_value=self.devices()), \
                    mock.patch.object(launcher, "sample_devices", return_value=self.samples(80000)), \
                    mock.patch.object(launcher.subprocess, "Popen") as popen:
                with self.assertRaises(launcher.MemoryHeadroomError):
                    launcher.launch(args)
            popen.assert_not_called()
            root = args.output_dir / "node-00"
            snapshot = json.loads((root / "telemetry-000001.json").read_text())
            self.assertEqual(snapshot["stage"], "before_worker_launch")
            failure = json.loads((root / "failure.json").read_text())
            self.assertEqual(failure["failure_category"], "WHOLE_CARD_MEMORY_HEADROOM")
            self.assertEqual(failure["child_exit_codes"], [])

    def test_active_breach_terminates_all_children_preserving_closed_records(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            args = self.args(temporary)
            children = []
            def spawn(command, **kwargs):
                process = FakeProcess()
                children.append(process)
                output = Path(command[command.index("--output-dir") + 1]) / "records"
                output.mkdir(parents=True)
                (output / "record-000001.jsonl").write_text('{"closed": true}\n')
                return process
            clock = itertools.count(0, 5)
            with mock.patch.dict(launcher.os.environ, self.environment(), clear=True), \
                    mock.patch.object(launcher, "node_devices", return_value=self.devices()), \
                    mock.patch.object(launcher, "sample_devices", side_effect=[self.samples(), self.samples(80000)]), \
                    mock.patch.object(launcher.time, "monotonic", side_effect=lambda: next(clock)), \
                    mock.patch.object(launcher.time, "sleep"), \
                    mock.patch.object(launcher.subprocess, "Popen", side_effect=spawn):
                with self.assertRaises(launcher.MemoryHeadroomError):
                    launcher.launch(args)
            self.assertEqual(len(children), 16)
            self.assertTrue(all(child.terminated and not child.killed for child in children))
            self.assertEqual(len(list(args.output_dir.glob("worker-*/records/record-000001.jsonl"))), 16)
            root = args.output_dir / "node-00"
            self.assertEqual(json.loads((root / "telemetry-000002.json").read_text())["stage"], "workers_active")
            self.assertEqual(json.loads((root / "failure.json").read_text())["last_closed_telemetry_sequence"], 2)
            self.assertFalse((root / "complete.json").exists())


if __name__ == "__main__":
    unittest.main()
