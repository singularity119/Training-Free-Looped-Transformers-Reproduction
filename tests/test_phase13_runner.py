import json
from pathlib import Path
import unittest

from tflt.loopscope.phase13_runner import ARMS, assignments, extract, load_panel, selected_cells

ROOT = Path(__file__).resolve().parents[1]


class RunnerTests(unittest.TestCase):
    def test_frozen_panel_and_complete_sharding(self):
        panel = load_panel(ROOT / ".planning/phase13/gate_a/panel.jsonl")
        self.assertEqual(sum(p["detailed_diagnostic"] for p in panel), 48)
        pairs = [(p["identity"], arm) for rank in range(7) for p, arm in assignments(panel, 7, rank)]
        self.assertEqual(len(pairs), 3840)
        self.assertEqual(len(set(pairs)), 3840)
        self.assertEqual({arm for _, arm in pairs}, set(ARMS))

    def test_frozen_recipes(self):
        cells = selected_cells()
        self.assertIsNone(cells["Native"]["k"])
        for arm in ARMS[1:]:
            c = cells[arm]
            self.assertEqual((c["k"], c["window"], c["h"], c["cache_strategy"], c["decode_mode"]),
                             (2, [15, 18], .5, "first", "full"))
            self.assertEqual(c["max_new_tokens"], 8192)
        config = json.loads((ROOT / "configs/loopscope/phase13_development.json").read_text())
        self.assertEqual(config["arms"], list(ARMS))
        self.assertEqual(config["generations"], 3840)

    def test_gpqa_blind_frozen_parser(self):
        good = extract({"stratum": "gpqa_main"}, "Final answer: (C)")
        bad = extract({"stratum": "gpqa_main"}, "I think C")
        self.assertEqual(good["predicted_label"], "C")
        self.assertIsNone(bad["predicted_label"])


if __name__ == "__main__":
    unittest.main()
