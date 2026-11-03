"""Targeted node-routing and explicit preflight-selection checks; no CUDA/cloud."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/loopscope" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


multinode = load_script("phase13_multinode_start")
single = load_script("phase13_start")


def environment(rank):
    return {"RANK": str(rank), "LOCAL_RANK": str(rank % 8), "WORLD_SIZE": "16",
            "LOCAL_WORLD_SIZE": "8", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}


class MultinodeTests(unittest.TestCase):
    def test_delayed_completion_visibility_and_partial_json(self):
        completion = dict(status="RAW_AND_BLIND_EXTRACTION_COMPLETE", pair_count=960)
        with patch.object(Path, "read_text", side_effect=[FileNotFoundError("not yet visible"),
                '{"status":', json.dumps(completion)]) as read, \
                patch.object(multinode.time, "monotonic", side_effect=[0, 0, 2]), \
                patch.object(multinode.time, "sleep") as sleep:
            self.assertEqual(multinode.read_completion(Path("attempt_complete.json")), completion)
        self.assertEqual(read.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 2])

    def test_missing_completion_times_out(self):
        with patch.object(Path, "read_text", side_effect=FileNotFoundError("missing")), \
                patch.object(multinode.time, "monotonic", side_effect=[0, 0, 120]), \
                patch.object(multinode.time, "sleep") as sleep:
            with self.assertRaisesRegex(TimeoutError, "not readable after 120s") as raised:
                multinode.read_completion(Path("attempt_complete.json"))
        self.assertIsInstance(raised.exception.__cause__, FileNotFoundError)
        sleep.assert_called_once_with(2)

    def test_completion_io_permission_error_is_not_retried(self):
        with patch.object(Path, "read_text", side_effect=PermissionError("denied")), \
                patch.object(multinode.time, "sleep") as sleep:
            with self.assertRaises(PermissionError):
                multinode.read_completion(Path("attempt_complete.json"))
        sleep.assert_not_called()

    def test_only_two_consistent_leaders(self):
        self.assertEqual([r for r in range(16) if multinode.node_binding(environment(r))[1]], [0, 8])
        self.assertEqual(multinode.node_binding(environment(8)), (1, True))
        bad = environment(8)
        bad["LOCAL_RANK"] = "1"
        with self.assertRaises(ValueError):
            multinode.node_binding(bad)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "not-created"
            multinode.run(root, environment(9))
            self.assertFalse(root.exists())

    def test_real_child_receives_local_ranks_and_isolated_roots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            launcher = root / "fake_launcher.py"
            launcher.write_text("import json,os,sys\nfrom pathlib import Path\n"
                "r=Path(sys.argv[sys.argv.index('--root')+1])\n"
                "(r/'seen.json').write_text(json.dumps(dict(os.environ)))\n"
                "(r/'attempt_complete.json').write_text(json.dumps(dict(status='RAW_AND_BLIND_EXTRACTION_COMPLETE',pair_count=6)))\n")
            for node, rank in enumerate((0, 8)):
                node_root = root / f"node-{node}"
                node_root.mkdir()
                (node_root / "experiment.json").write_text(json.dumps(dict(allocated_gpus=8,
                    panel_mode="gpqa_full448", pairs_file="pairs.json", timeout_seconds=10, source_commit="test")))
                multinode.run(root, environment(rank), launcher)
                seen = json.loads((node_root / "seen.json").read_text())
                self.assertEqual((seen["RANK"], seen["WORLD_SIZE"], seen["LOCAL_WORLD_SIZE"]), ("0", "8", "8"))
                self.assertEqual(seen["PHASE13_GLOBAL_RANK"], str(rank))
                receipt = json.loads((node_root / "multinode/launch.json").read_text())
                self.assertEqual(receipt["platform_environment"]["RANK"], str(rank))
                self.assertEqual(receipt["global_allocated_gpus"], 16)
                self.assertEqual(receipt["node_root"], str(node_root))

    def test_child_failure_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            node = root / "node-0"
            node.mkdir()
            (node / "experiment.json").write_text(json.dumps(dict(allocated_gpus=8,
                panel_mode="gpqa_full448", pairs_file="pairs.json", timeout_seconds=10, source_commit="test")))
            launcher = root / "fail.py"
            launcher.write_text("raise SystemExit(2)\n")
            with self.assertRaises(Exception):
                multinode.run(root, environment(0), launcher)
            failure = json.loads((node / "multinode/failure.json").read_text())
            self.assertEqual(failure["child_exit_code"], 2)
            self.assertFalse((node / "multinode/complete.json").exists())


class PreflightSelectionTests(unittest.TestCase):
    def test_explicit_six_arm_identity_overrides_shortest(self):
        from tflt.loopscope import phase13_runner as runner
        panel = [dict(panel_index=i, identity=f"id-{i}", stratum="gpqa_main", detailed_diagnostic=False)
                 for i in range(2)]
        tokenizer = types.SimpleNamespace(all_special_ids=[0], pad_token_id=0,
            encode=lambda prompt, **kwargs: [1] * (2 if prompt == "short" else 3))
        fake_transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bootstrap").mkdir()
            model = root / "model"
            model.mkdir()
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
                (model / name).write_text("{}")
            (model / "model.safetensors").write_bytes(b"fixture")
            config = dict(mode="preflight", panel_mode="gpqa_full448", gpu_family="A100", allocated_gpus=8,
                active_gpu_indices=[0], packing=1, timeout_seconds=1740, source_commit="test",
                model_mount=str(model), inference_mount="unused", gpqa_pool_mount="pool", pairs_file="pairs.json")
            (root / "experiment.json").write_text(json.dumps(config))
            pairs = [dict(panel_index=1, identity="id-1", cell_key=arm) for arm in runner.ARMS]
            (root / "pairs.json").write_text(json.dumps(pairs))
            rows = [dict(prompt="short", input_ids=[1]*2), dict(prompt="long", input_ids=[1]*3)]
            with patch.dict(sys.modules, {"transformers": fake_transformers}), \
                    patch.object(runner, "load_panel", return_value=panel) as load_panel, \
                    patch.object(runner, "load_selected_inputs", return_value=rows), \
                    patch.object(runner, "prepare_row", side_effect=lambda row, tok: row), \
                    patch.object(single.importlib.metadata, "version", return_value="test"):
                single.prepare_inputs(root)
            load_panel.assert_called_once_with(root / "panel.jsonl", panel_mode="gpqa_full448")
            self.assertEqual(json.loads((root / "bootstrap/selected_pairs.json").read_text()), pairs)
            inventory = json.loads((root / "bootstrap/input_inventory.json").read_text())
            self.assertEqual(inventory["shortest"]["identity"], "id-0")
            self.assertEqual(inventory["panel_mode"], "gpqa_full448")
            self.assertEqual(inventory["selected_pair_count"], 6)


if __name__ == "__main__":
    unittest.main()
