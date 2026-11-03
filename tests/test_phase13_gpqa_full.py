import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tflt.loopscope.phase13_runner import (
    ARMS, GPQA_DETAILED_SOURCE_INDICES, GPQA_ID_PREFIX,
    assignments, load_panel, load_selected_inputs)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("worker13", ROOT / "scripts/loopscope/phase13_worker.py")
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


class GPQAFullTests(unittest.TestCase):
    def panel(self):
        return [{"panel_index": i, "source_index": i, "stratum": "gpqa_main",
                 "identity": GPQA_ID_PREFIX + str(i),
                 "detailed_diagnostic": i in GPQA_DETAILED_SOURCE_INDICES} for i in range(448)]

    def test_explicit_full_mode_and_original_detailed_identities(self):
        original = load_panel(ROOT / ".planning/phase13/gate_a/panel.jsonl")
        self.assertEqual(len(original), 640)
        old_detail = {p["identity"] for p in original if p["stratum"] == "gpqa_main" and p["detailed_diagnostic"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.jsonl"
            path.write_text("\n".join(map(json.dumps, self.panel())))
            panel = load_panel(path, "gpqa_full448")
            self.assertEqual({p["identity"] for p in panel if p["detailed_diagnostic"]}, old_detail)
            self.assertEqual(len(assignments(panel)), 2688)
            with self.assertRaises(ValueError):
                load_panel(path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                worker.run(worker.parser().parse_args(["--panel", str(path), "--panel-mode", "gpqa_full448"]))
            self.assertEqual(json.loads(output.getvalue())["assigned_generations"], 2688)

    def test_remaining_320_shards_exclude_reused_128(self):
        panel = self.panel()
        old = {p["identity"] for p in load_panel(ROOT / ".planning/phase13/gate_a/panel.jsonl") if p["stratum"] == "gpqa_main"}
        pairs = [{"panel_index": p["panel_index"], "identity": p["identity"], "cell_key": arm}
                 for p in panel if p["identity"] not in old for arm in ARMS]
        actual = [(p["identity"], arm) for rank in range(96)
                  for p, arm in assignments(panel, 96, rank, pairs)]
        self.assertEqual(len(actual), 1920)
        self.assertEqual(len(set(actual)), 1920)
        self.assertFalse({p for p, _ in actual} & old)

    def test_gpqa_only_input_load_does_not_open_unrelated_inference(self):
        panel = self.panel()
        pool = {"rows": [{"identity": p["identity"], "source_index": p["source_index"],
                           "task": "gpqa_main"} for p in panel]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.json"
            path.write_text(json.dumps(pool))
            # Pool's existing format validator is unchanged; this tests only input routing.
            with patch("tflt.loopscope.phase11_instruct2507.validate_pool"):
                rows = load_selected_inputs(panel, None, path)
            self.assertEqual(len(rows), 448)
            self.assertEqual(rows[-1]["source_index"], 447)


if __name__ == "__main__":
    unittest.main()
