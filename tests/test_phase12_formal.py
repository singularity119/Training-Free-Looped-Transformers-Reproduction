"""Focused CPU checks for the A100 sixteen-worker formal path and recovery."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/loopscope"))
import phase12_launch as launcher
import phase12_worker as worker
from tflt.loopscope.phase12_pipeline import CELLS, missing_work, synthetic_inputs


class Phase12FormalTests(unittest.TestCase):
    def test_a100_inventory_requires_eight_visible_devices(self):
        inventory = "\n".join(f"GPU-{i}, NVIDIA A100-SXM4-80GB, 81920" for i in range(8))
        with patch.object(launcher.subprocess, "check_output", side_effect=[inventory, "8\n"]):
            devices, evidence = launcher.node_devices({}, 8, "A100")
        self.assertEqual(devices, [f"GPU-{i}" for i in range(8)])
        self.assertEqual(evidence["cuda_device_count"], 8)
        self.assertTrue(all("A100" in row["name"] for row in evidence["inventory"]))
        with patch.object(launcher.subprocess, "check_output", return_value=inventory):
            with self.assertRaises(ValueError):
                launcher.node_devices({}, 8, "H20")
        with patch.object(launcher.subprocess, "check_output", side_effect=[inventory, "7\n"]):
            with self.assertRaises(ValueError):
                launcher.node_devices({}, 8, "A100")

    def test_both_a100_leaders_pass_exact_device_family_to_sixteen_workers(self):
        calls = []

        class Process:
            def __init__(self, command, **kwargs):
                calls.append((command, kwargs))

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(total_gpus=16, synthetic=False, timeout_seconds=7 * 86400,
                gpu_family="A100", output_dir=Path(directory), inference_dir=Path("/inputs"),
                model_dir=Path("/model"), source_commit="formal-source", selection_file=None,
                cells=None)
            for outer_rank in (0, 8):
                env = dict(RANK=str(outer_rank), LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
                with patch.dict(os.environ, env, clear=True), \
                        patch.object(launcher, "node_devices", return_value=(list(range(8)), {})) as inventory, \
                        patch.object(launcher.subprocess, "Popen", side_effect=Process):
                    launcher.launch(args)
                    self.assertEqual(inventory.call_args.args[1:], (8, "A100"))
            self.assertTrue((args.output_dir / "node-00/complete.json").exists())
            self.assertTrue((args.output_dir / "node-01/complete.json").exists())
        self.assertEqual(len(calls), 16)
        self.assertEqual([int(cmd[cmd.index("--rank") + 1]) for cmd, _ in calls], list(range(16)))
        for index, (cmd, kwargs) in enumerate(calls):
            self.assertEqual(cmd[cmd.index("--gpu-family") + 1], "A100")
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(index % 8))
            self.assertFalse({"RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR"} & set(kwargs["env"]))
            self.assertNotIn("--synthetic", cmd)
            self.assertNotIn("--synthetic-max-new-tokens", cmd)

    def test_worker_formal_gpu_argument_keeps_generation_frozen(self):
        parsed = worker.parser().parse_args(["--inference-dir", "/inputs", "--model-dir", "/model",
            "--output-dir", "/output", "--world-size", "16", "--gpu-family", "A100"])
        self.assertEqual(parsed.gpu_family, "A100")
        self.assertFalse(parsed.synthetic)
        self.assertEqual(worker.generation_options()["max_new_tokens"], 8192)
        self.assertFalse(worker.generation_options()["do_sample"])

    def test_resume_preserves_success_and_retries_only_missing_or_failed_pairs(self):
        inputs = synthetic_inputs()
        ok = dict(identity=inputs[0]["identity"], cell_key="native", status="OK",
                  raw_completion="Answer: (A)", extraction={"extraction_status": "ok"})
        # A parse failure is still a successfully acquired prediction, never a retry trigger.
        parse_failed = dict(identity=inputs[0]["identity"], cell_key="loop_k2", status="OK",
                            raw_completion="No explicit final", extraction={"extraction_status": "no_explicit_final"})
        engineering_failed = dict(identity=inputs[1]["identity"], cell_key="native",
                                  status="ENGINEERING_FAILED", raw_completion=None,
                                  extraction={"extraction_status": "engineering_failure"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attempt.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in (ok, parse_failed, engineering_failed)))
            selected = missing_work(inputs, [path])
        expected = {(index, cell) for index in range(len(inputs)) for cell in CELLS}
        expected -= {(0, "native"), (0, "loop_k2")}
        self.assertEqual({(item["canonical_index"], item["cell_key"]) for item in selected}, expected)
        self.assertEqual(len(selected), len(expected))
        routed = [item for rank in range(16)
                  for item in worker.select_work(inputs, 16, rank, CELLS, selected)]
        self.assertEqual({(item["canonical_index"], item["cell_key"]) for item in routed}, expected)
        self.assertEqual(len(routed), len(expected))

    def test_resume_rejects_records_outside_frozen_identity_or_cell(self):
        inputs = synthetic_inputs()
        for identity, cell in (("outside", "native"), (inputs[0]["identity"], "outside")):
            with self.subTest(identity=identity, cell=cell), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "attempt.jsonl"
                path.write_text(json.dumps({"identity": identity, "cell_key": cell,
                                            "status": "ENGINEERING_FAILED"}) + "\n")
                with self.assertRaises(ValueError):
                    missing_work(inputs, [path])


if __name__ == "__main__":
    unittest.main()
