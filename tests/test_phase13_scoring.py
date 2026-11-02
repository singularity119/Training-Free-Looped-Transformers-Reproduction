import unittest
import importlib.util
from pathlib import Path
import random

import numpy as np

from tflt.loopscope.phase13_scoring import compare, exact_mcnemar, holm_adjust


class Phase13ScoringTests(unittest.TestCase):
    def test_original_448_option_mapping_and_identity(self):
        path = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase13_score.py"
        spec = importlib.util.spec_from_file_location("phase13_score_entry", path)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        rng = random.Random(20261008)
        gold, source, pool = [], [], []
        for i in range(448):
            permutation = list(range(4))
            rng.shuffle(permutation)
            values = [f"answer-{i}-{j}" for j in range(4)]
            source.append(dict(zip(["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"], [str(i)] + values)))
            gold.append({"identity": str(i), "gold_letter": "ABCD"[permutation.index(0)], "option_source_indices": permutation})
            pool.append({"source_index": i, "identity": str(i), "question": str(i), "choices": [values[j] for j in permutation]})
        entry.verify_gpqa(gold, source, pool)
        pool[1]["choices"] = pool[1]["choices"][::-1]
        with self.assertRaises(AssertionError):
            entry.verify_gpqa(gold, source, pool)
        pool[1]["choices"] = pool[1]["choices"][::-1]
        pool[1]["identity"] = "0"
        with self.assertRaises(AssertionError):
            entry.verify_gpqa(gold, source, pool)

    def test_exact_mcnemar_extremes_and_symmetry(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(1, 1), 1)
        self.assertEqual(exact_mcnemar(10, 0), 2 / 1024)
        self.assertEqual(exact_mcnemar(0, 10), 2 / 1024)
        self.assertEqual(exact_mcnemar(3, 1), 0.625)

    def test_paired_direction_and_denominator(self):
        a, b = [1, 1, 0, 1], [0, 1, 1, 0]
        r = compare([(a, b)], method="mcnemar")
        self.assertEqual((r["n"], r["wrong_to_right"], r["right_to_wrong"]), (4, 2, 1))
        self.assertEqual(r["delta_pp"], 25)
        self.assertEqual(r, compare([(a, b)], method="mcnemar"))
        reverse = compare([(b, a)], method="mcnemar")
        self.assertEqual(reverse["delta_pp"], -25)
        np.testing.assert_allclose(reverse["ci95_pp"], -np.asarray(r["ci95_pp"])[::-1])

    def test_fixed_task_macro_and_permutation_add_one(self):
        # Unequal toy sizes expose accidental micro weighting. All discordant
        # pairs share sign: |T| is maximal only if every swap sign agrees.
        pairs = [([1], [0]), ([1, 1], [0, 0]), ([1, 1, 1], [0, 0, 0]), ([0] * 4, [0] * 4)]
        r = compare(pairs, method="bbh_permutation")
        self.assertEqual(r["delta_pp"], 75)
        self.assertEqual(r["ci95_pp"], [75, 75])
        self.assertEqual(r["n"], 10)
        self.assertEqual(r["p_raw"], (r["permutation_exceedances"] + 1) / 100001)
        self.assertAlmostEqual(r["p_raw"], 2 / 64, delta=0.003)
        same = compare([([1, 0], [1, 0])] * 4, method="bbh_permutation")
        self.assertEqual(same["p_raw"], 1)
        self.assertEqual(same["ci95_pp"], [0, 0])

    def test_holm_original_order_and_fifteen_family(self):
        self.assertEqual(holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        self.assertEqual(holm_adjust([0.001] + [1] * 14), [0.015] + [1] * 14)

    def test_missing_correctness_is_not_zero(self):
        with self.assertRaises(ValueError):
            compare([([1, np.nan], [0, 0])], method="mcnemar")


if __name__ == "__main__":
    unittest.main()
