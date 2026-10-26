"""CPU checks for the resource and numerical boundaries used by Phase12."""
from pathlib import Path
import argparse
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/loopscope"))
import phase12_worker as worker
import phase12_launch as launcher
from tflt.loopscope.phase11_runtime import make_runtime


class WorkerTests(unittest.TestCase):
    def test_formal8192_and_synthetic_controls(self):
        actual = worker.generation_options()
        self.assertEqual(actual["max_new_tokens"], 8192)
        self.assertEqual(actual["eos_token_id"], [151645, 151643])
        self.assertFalse(actual["do_sample"])
        self.assertNotIn("min_new_tokens", actual)
        self.assertEqual(worker.generation_options(True, 512, 128)["min_new_tokens"], 128)
        with self.assertRaises(ValueError):
            worker.generation_options(False, 32)

    def test_native_and_plain_loop_create_no_spectral_runtime(self):
        for arm in ("Native", "Loop"):
            self.assertIsNone(make_runtime({"arm": arm}))
        for policy, k, strength in (("current_t", 2, .5), ("fixed_t0", 3, .9)):
            runtime = make_runtime(dict(arm="Online", direction_policy=policy, k=k, strength=strength,
                                        damping_scope="full"))
            self.assertEqual(runtime.strength, strength)
            self.assertEqual(runtime.k, k)
            self.assertEqual(runtime.damping_scope, "full")

    def test_original_layer_calls_prove_plain_loop_repetition(self):
        class Handle:
            def remove(self):
                pass
        class Layer:
            def register_forward_pre_hook(self, hook, with_kwargs):
                self.hook = hook
                return Handle()
        class Model:
            pass
        model = Model()
        model.model = Model()
        model.model.layers = [Layer() for _ in range(36)]
        calls = worker.LayerCalls(model)
        for i in range(15, 19):
            calls.counts[str(i)] = {"prefill": 3, "decode": 6}
        evidence = calls.validate({"arm": "Loop", "k": 2}, {"prefill_count": 1, "decode_count": 2})
        self.assertFalse(evidence["spectral_runtime_created"])
        self.assertEqual(evidence["calls_per_forward_per_layer"], 3)
        with self.assertRaises(ValueError):
            calls.validate({"arm": "Native", "k": 1}, {"prefill_count": 1, "decode_count": 2})
        calls.close()

    def test_sixteen_rank_routing_and_clean_child_environment(self):
        for rank in range(16):
            env = dict(RANK=str(rank), LOCAL_RANK=str(rank % 8), WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            self.assertEqual(launcher.topology(env, 16), (rank, rank % 8, rank // 8, 8))
        self.assertEqual(launcher.topology({}, 1), (0, 0, 0, 1))
        child = launcher.child_environment(dict(RANK="8", WORLD_SIZE="16", MASTER_ADDR="remote",
            LOCAL_RANK="0", TORCHELASTIC_RUN_ID="old", KEEP="yes"), "GPU-device", 8)
        self.assertFalse(set(child) & {"RANK", "WORLD_SIZE", "MASTER_ADDR", "LOCAL_RANK", "TORCHELASTIC_RUN_ID"})
        self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "GPU-device")
        self.assertEqual(child["PHASE12_WORKER_RANK"], "8")
        self.assertEqual(child["KEEP"], "yes")

    def test_declared_canary_selection_intersects_fixed_rank_without_duplicates(self):
        from tflt.loopscope.phase12_pipeline import CELLS
        rows = [{"identity": f"synthetic/{index}", "benchmark": "math500", "canonical_index": index}
                for index in range(3)]
        selection = [{"canonical_index": 0, "cell_key": "native"},
                     {"canonical_index": 2, "cell_key": "fixed_t0_k3_l09"}]
        work = [item for rank in range(16) for item in worker.select_work(rows, 16, rank, CELLS, selection)]
        self.assertEqual({(r["canonical_index"], r["cell_key"], r["rank"]) for r in work},
                         {(0, "native", 0), (2, "fixed_t0_k3_l09", 14)})
        self.assertEqual(len(worker.select_work(rows, 1, 0, CELLS)), 15)
        for invalid in (selection + selection[:1], [{"canonical_index": 3, "cell_key": "native"}],
                        [{"canonical_index": 0, "cell_key": "unknown"}]):
            with self.assertRaises(ValueError):
                worker.select_work(rows, 16, 0, CELLS, invalid)

    def test_h20_inventory_and_visible_allocation(self):
        inventory = "\n".join(f"GPU-{i}, NVIDIA H20, 97871" for i in range(8))
        with patch.object(launcher.subprocess, "check_output", side_effect=[inventory, "8\n"]):
            devices, evidence = launcher.node_devices({}, 8)
        self.assertEqual(devices, [f"GPU-{i}" for i in range(8)])
        self.assertEqual(evidence["cuda_device_count"], 8)
        with patch.object(launcher.subprocess, "check_output", return_value="GPU-0, NVIDIA A100, 81920"):
            with self.assertRaises(ValueError):
                launcher.node_devices({}, 1)

    def test_both_node_leaders_launch_exactly_sixteen_independent_ranks(self):
        calls = []
        class Process:
            def __init__(self, command, **kwargs):
                calls.append((command, kwargs))
            def wait(self, timeout=None):
                return 0
            def poll(self):
                return 0
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(total_gpus=16, synthetic=False, timeout_seconds=86400,
                output_dir=Path(directory), inference_dir=Path("/inputs"), model_dir=Path("/model"),
                source_commit="source", cells=None, selection_file=Path("/canary-selection.json"))
            for rank in (0, 8):
                env = dict(RANK=str(rank), LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
                with patch.dict(os.environ, env, clear=True), \
                        patch.object(launcher, "node_devices", return_value=(list(range(8)), {})), \
                        patch.object(launcher.subprocess, "Popen", side_effect=Process):
                    launcher.launch(args)
            self.assertTrue((args.output_dir / "node-00/complete.json").exists())
            self.assertTrue((args.output_dir / "node-01/complete.json").exists())
        self.assertEqual(len(calls), 16)
        actual_ranks = [int(cmd[cmd.index("--rank") + 1]) for cmd, kwargs in calls]
        self.assertEqual(actual_ranks, list(range(16)))
        self.assertTrue(all(cmd[cmd.index("--selection-file") + 1] == "/canary-selection.json"
                            for cmd, kwargs in calls))
        self.assertTrue(all("--synthetic" not in cmd and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(i % 8)
                            for i, (cmd, kwargs) in enumerate(calls)))


if __name__ == "__main__":
    unittest.main()
