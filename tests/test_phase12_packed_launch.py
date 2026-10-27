"""CPU verification of missing-only packed routing and owned-process cleanup."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/loopscope"))
import phase12_packed_launch as packed
from tflt.loopscope.phase12_pipeline import CELLS


def population(count=40):
    return [{"identity": "test/%d" % i, "benchmark": "logiqa2", "canonical_index": i}
            for i in range(count)]


def pairs(rows):
    return [{"canonical_index": row["canonical_index"], "cell_key": cell}
            for row in rows for cell in CELLS]


class PackedTests(unittest.TestCase):
    def test_whole_card_telemetry_requires_eight_numeric_unique_gpu_samples(self):
        inventory = "\n".join("GPU-%d, 20480, 81920, 95" % i for i in range(8))
        with patch.object(packed.subprocess, "check_output", return_value=inventory) as query:
            samples = packed.sample_devices()
        self.assertEqual(len(samples), 8)
        self.assertEqual(samples[0]["memory_used_mib"], 20480)
        self.assertEqual(query.call_args.kwargs["timeout"], 15)
        for invalid in (inventory.splitlines()[0], inventory.replace("GPU-1", "GPU-0"),
                        inventory.replace("20480", "N/A"), inventory.replace("20480", "nan")):
            with patch.object(packed.subprocess, "check_output", return_value=invalid), self.assertRaises(ValueError):
                packed.sample_devices()

    def test_sixteen_rank_packing_two_covers_only_missing_without_repeating_parsefail_success(self):
        rows = population(8583)
        # Parent recovery already retained these successful generations, including
        # a parse failure. Extraction quality must not reinsert them into scheduling.
        retained = {(0, "native"), (1, "current_t_k2_l05")}
        missing = [item for item in pairs(rows)
                   if (item["canonical_index"], item["cell_key"]) not in retained]
        plan = packed.slot_assignments(rows, missing, 2)
        self.assertEqual(len(plan), 32)
        actual = []
        for item in plan:
            self.assertIn(item["slot"], (0, 1))
            for pair in item["selection"]:
                key = (pair["canonical_index"], pair["cell_key"])
                self.assertEqual(item["rank"], (key[0] * 5 + CELLS.index(key[1])) % 16)
                actual.append(key)
        self.assertEqual(len(actual), len(set(actual)))
        self.assertFalse(set(actual) & retained)
        self.assertEqual(set(actual) | retained,
                         {(row["canonical_index"], cell) for row in rows for cell in CELLS})

    def test_bad_selection_and_packing_are_rejected(self):
        selection = pairs(population(1))
        for invalid in (selection + selection[:1], [{"canonical_index": 1, "cell_key": "native"}]):
            with self.assertRaises(ValueError):
                packed.slot_assignments(population(1), invalid, 2)
        for invalid in (0, 5, True):
            with self.assertRaises(ValueError):
                packed.slot_assignments(population(1), selection, invalid)

    def test_both_leaders_launch_distinct_slots_on_shared_card_and_clean_environment(self):
        calls = []
        class Process:
            def __init__(self, command, **kwargs):
                calls.append((command, kwargs))
            def poll(self):
                return 0
        rows = population()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / "missing.json"
            selection.write_text(json.dumps(pairs(rows)))
            args = argparse.Namespace(total_gpus=16, packing=2, timeout_seconds=30,
                output_dir=root / "runs", inference_dir=Path("/inference"), model_dir=Path("/model"),
                selection_file=selection, source_commit="source", gpu_family="A100")
            for leader in (0, 8):
                env = dict(RANK=str(leader), LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8",
                           MASTER_ADDR="peer", TORCHELASTIC_RUN_ID="old", KEEP="yes")
                with patch.dict(os.environ, env, clear=True), patch.object(packed, "load_inputs", return_value=rows), \
                     patch.object(packed, "node_devices", return_value=(["GPU-%d" % i for i in range(8)], {})), \
                     patch.object(packed.subprocess, "Popen", side_effect=Process), patch("builtins.print"), \
                     patch.object(packed, "sample_devices", return_value=[{"uuid": "GPU-%d" % i,
                         "memory_used_mib": 20000, "memory_total_mib": 81920,
                         "utilization_gpu_percent": 95} for i in range(8)]):
                    packed.launch(args)
            manifests = [json.loads((args.output_dir / ("node-%02d" % node) / "complete.json").read_text())
                         for node in range(2)]
            self.assertEqual(sum(item["assigned_count"] for item in manifests), len(pairs(rows)))
            telemetry = json.loads((args.output_dir / "node-00/telemetry-000001.json").read_text())
            self.assertEqual(telemetry["max_sampled_memory_used_mib"], 20000)
            self.assertEqual(len(telemetry["gpu_samples"]), 8)
            outputs = []
            scheduled = []
            for command, kwargs in calls:
                self.assertEqual(command[command.index("--world-size") + 1], "16")
                self.assertEqual(command[command.index("--packing") + 1], "2")
                self.assertNotIn("--synthetic", command)
                rank = int(command[command.index("--rank") + 1])
                slot = int(command[command.index("--slot") + 1])
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-%d" % (rank % 8))
                self.assertEqual(kwargs["env"]["PHASE12_WORKER_SLOT"], str(slot))
                self.assertFalse(set(kwargs["env"]) & {"RANK", "WORLD_SIZE", "MASTER_ADDR", "TORCHELASTIC_RUN_ID"})
                self.assertEqual(kwargs["env"]["KEEP"], "yes")
                self.assertNotIn("stdout", kwargs)
                outputs.append(command[command.index("--output-dir") + 1])
                scheduled.extend(json.loads(Path(command[command.index("--selection-file") + 1]).read_text()))
            self.assertEqual(len(calls), 32)
            self.assertEqual(len(set(outputs)), 32)
            self.assertCountEqual(scheduled, pairs(rows))

    def test_empty_slots_do_not_start_models(self):
        rows = population(1)
        plan = packed.slot_assignments(rows, [{"canonical_index": 0, "cell_key": "native"}], 4)
        self.assertEqual(plan, [{"rank": 0, "slot": 0,
            "selection": [{"canonical_index": 0, "cell_key": "native"}]}])
        self.assertEqual(packed.slot_assignments(rows, [], 2), [])

    def test_failure_terminates_only_live_owned_children(self):
        processes = []
        class Process:
            def __init__(self, command, **kwargs):
                self.code = 1 if not processes else None
                self.terminated = False
                processes.append(self)
            def poll(self):
                return self.code
            def terminate(self):
                self.terminated = True
                self.code = -15
        rows = population(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / "missing.json"
            selection.write_text(json.dumps(pairs(rows)))
            args = argparse.Namespace(total_gpus=16, packing=2, timeout_seconds=30,
                output_dir=root / "runs", inference_dir=Path("/inference"), model_dir=Path("/model"),
                selection_file=selection, source_commit="source", gpu_family="A100")
            env = dict(RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            with patch.dict(os.environ, env, clear=True), patch.object(packed, "load_inputs", return_value=rows), \
                 patch.object(packed, "node_devices", return_value=(list(range(8)), {})), \
                 patch.object(packed.subprocess, "Popen", side_effect=Process), patch("builtins.print"), \
                 patch.object(packed, "sample_devices", return_value=[{"uuid": "GPU-%d" % i,
                     "memory_used_mib": 20000, "memory_total_mib": 81920,
                     "utilization_gpu_percent": 95} for i in range(8)]), \
                 self.assertRaisesRegex(ValueError, "workers failed"):
                packed.launch(args)
            self.assertFalse(processes[0].terminated)
            self.assertTrue(all(process.terminated for process in processes[1:]))
            self.assertTrue((args.output_dir / "node-00/failure.json").exists())


if __name__ == "__main__":
    unittest.main()
