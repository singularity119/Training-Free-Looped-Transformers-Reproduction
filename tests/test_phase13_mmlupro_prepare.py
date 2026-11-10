"""Synthetic checks for source identity, historical rendering, and gold projection."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "mmlupro_prepare", ROOT / "scripts/loopscope/phase13_mmlupro_prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class GoldGuard(dict):
    def __getitem__(self, key):
        if key in ("answer", "answer_index", "cot_content"):
            raise AssertionError("test gold accessed")
        return super().__getitem__(key)


class PrepareTests(unittest.TestCase):
    def fixture(self):
        targets = [GoldGuard(question_id=1000 + i, question=f"question {i}",
                             options=["z", "a", "x", "b", "q"], src="synthetic",
                             category="zeta" if i % 2 == 0 else "alpha") for i in range(50)]
        validation = [dict(question_id=i, question=f"demo {i}", options=["second", "first"],
                           category="zeta" if i < 5 else "alpha", src="synthetic",
                           cot_content="A: Let's think step by step. Reason.\nThe answer is (B).",
                           answer="B") for i in range(10)]
        source = dict(revision=prepare.MMLU_REVISION, split="test", count=50,
                      validation=dict(revision=prepare.MMLU_REVISION, count=10),
                      demonstration_indices={"zeta": list(range(5)), "alpha": list(range(5, 10))})
        return targets, validation, source

    def test_half_up_shared_rng_and_preserved_identity(self):
        import numpy as np
        targets, validation, source = self.fixture()
        rows, manifest = prepare.make_panel(targets, validation, source)
        rng = np.random.Generator(np.random.PCG64(20261110))
        expected = sorted(list(rng.choice(list(range(1, 50, 2)), 3, replace=False)) +
                          list(rng.choice(list(range(0, 50, 2)), 3, replace=False)))
        self.assertEqual([r["source_index"] for r in rows], expected)
        self.assertEqual(manifest["sample_count"], 6)  # 2.5 rounds upward in both domains
        for row in rows:
            self.assertTrue(row["identity"].endswith(f":test:{row['source_index']}:{row['question_id']}"))
            self.assertEqual(row["choices"], ["z", "a", "x", "b", "q"])
            self.assertEqual(row["choice_labels"], list("ABCDE"))
            self.assertEqual(row["user_message"].count("Final answer: (B)"), 5)
            self.assertNotIn("input_ids", row)
            self.assertFalse(row["target_gold_loaded"])
        self.assertEqual([d["category"] for d in manifest["domains"]], ["alpha", "zeta"])

    def test_changed_demo_order_rejected(self):
        targets, validation, source = self.fixture()
        source["demonstration_indices"]["zeta"].reverse()
        with self.assertRaisesRegex(ValueError, "demonstration order"):
            prepare.make_panel(targets, validation, source)

    def test_arrow_read_projects_before_materializing_rows(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.parquet"
            pq.write_table(pa.table({"question_id": [1], "question": ["q"],
                "options": [["b", "a"]], "category": ["alpha"], "src": ["synthetic"],
                "answer": ["secret"], "answer_index": [99], "cot_content": ["secret"]}), path)
            rows = prepare.read_projected(path, prepare.MMLU_SAFE_COLUMNS)
            self.assertEqual(set(rows[0]), set(prepare.MMLU_SAFE_COLUMNS))
            self.assertEqual(rows[0]["options"], ["b", "a"])


if __name__ == "__main__":
    unittest.main()
