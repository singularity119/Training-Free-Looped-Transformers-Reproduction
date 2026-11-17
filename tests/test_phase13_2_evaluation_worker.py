"""Gold-free scheduling, termination, and evidence-preserving resume checks."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "scripts/loopscope/phase13_2"
sys.path.insert(0, str(FOLDER))
spec = importlib.util.spec_from_file_location("gate_e_worker", FOLDER / "evaluation_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.row = {"identity": "x"}
        self.cell = {"group_id": "F3", "k": 3, "policy": "fixed_t0", "strength": .9}
        self.record = dict(identity="x", config_name="F3", config=self.cell,
            window=[15, 19], pair_index=0, kernel_policy="native_torch",
            attention_backend="sdpa", target_gold_loaded=False, max_new_tokens=8192,
            generated_ids=[42, 248046], input_ids=[5], generated_text="Final answer: (A)",
            truncated=False, stop_reason="eos")

    def validate(self, record):
        return worker.validate_record(record, self.row, self.cell, 15, 0)

    def test_eos_and_full_budget_are_valid(self):
        self.validate(self.record)
        truncated = dict(self.record, generated_ids=[42] * 8192,
                         truncated=True, stop_reason="max_new_tokens")
        self.validate(truncated)

    def test_infrastructure_short_output_is_not_complete(self):
        for change in ({"generated_ids": [42], "truncated": True, "stop_reason": "max_new_tokens"},
                       {"window": [13, 17]}, {"target_gold_loaded": True},
                       {"config": dict(self.cell, strength=.5)}):
            with self.assertRaises(ValueError):
                self.validate(dict(self.record, **change))

    def test_pair_partition_is_complete_disjoint_and_preserves_membership(self):
        rows = [{"identity": str(i)} for i in range(7)]
        configs = [{"group_id": str(i)} for i in range(3)]
        pairs = worker.pairs(rows, configs)
        shards = [[p for p in pairs if p[0] % 4 == i] for i in range(4)]
        self.assertEqual(sorted(p[0] for shard in shards for p in shard), list(range(21)))
        self.assertEqual([(p[1]["group_id"], p[2]["identity"]) for p in pairs],
                         [(c["group_id"], r["identity"]) for c in configs for r in rows])

    def test_resume_keeps_truncation_and_preserves_invalid_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "records").mkdir()
            good = dict(self.record, generated_ids=[42] * 8192,
                        truncated=True, stop_reason="max_new_tokens")
            (root / "records/0.json").write_text(json.dumps(good))
            (root / "records/bad.json").write_text("{")
            valid, invalid = worker.prior_pairs([root], [(0, self.cell, self.row)], 15)
            self.assertEqual(set(valid), {0})
            self.assertEqual(len(invalid), 1)
            self.assertTrue((root / "records/bad.json").exists())

    def test_conflicting_completed_results_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "records").mkdir()
            (root / "records/a.json").write_text(json.dumps(self.record))
            (root / "records/b.json").write_text(json.dumps(dict(self.record, generated_text="different")))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                worker.prior_pairs([root], [(0, self.cell, self.row)], 15)


if __name__ == "__main__":
    unittest.main()
