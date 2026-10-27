"""Synthetic-only checks for the Phase 12 frozen paired statistics."""
import importlib.util
from pathlib import Path
import unittest

MODULE = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase12_full_stats.py"
spec = importlib.util.spec_from_file_location("phase12_full_stats", MODULE)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class FullStatsTests(unittest.TestCase):
    def test_exact_mcnemar_and_holm(self):
        self.assertEqual(stats.exact_mcnemar(0, 0), 1)
        self.assertEqual(stats.exact_mcnemar(8, 0), 2 / 256)
        self.assertEqual(stats.exact_mcnemar(0, 8), 2 / 256)
        self.assertEqual(stats.exact_mcnemar(5, 5), 1)
        actual = stats.holm_adjust([0.04, 0.001, 0.02])
        for a, b in zip(actual, [0.04, 0.003, 0.04]):
            self.assertAlmostEqual(a, b)

    def test_all_equal_and_all_discordant(self):
        for macro in (False, True):
            identical = stats.paired_difference_statistics({"a": [(1, 1)] * 10}, macro=macro,
                    bootstrap_draws=200, permutation_draws=1000)
            self.assertEqual((identical["delta"], identical["ci_low"], identical["ci_high"], identical["p_raw"]),
                             (0, 0, 0, 1))
            gain = stats.paired_difference_statistics({"a": [(1, 0)] * 20}, macro=macro,
                    bootstrap_draws=200, permutation_draws=1000)
            loss = stats.paired_difference_statistics({"a": [(0, 1)] * 20}, macro=macro,
                    bootstrap_draws=200, permutation_draws=1000)
            self.assertEqual((gain["delta"], gain["ci_low"], gain["ci_high"]), (1, 1, 1))
            self.assertEqual((loss["delta"], loss["ci_low"], loss["ci_high"]), (-1, -1, -1))
            self.assertEqual(gain["wrong_to_right"], 20)
            self.assertEqual(loss["right_to_wrong"], 20)
            self.assertEqual(gain["p_raw"], loss["p_raw"])

    def test_macro_preserves_unequal_task_weight_and_reproducibility(self):
        pairs = {"a": [(1, 0)], "b": [(0, 1)] * 9}
        a = stats.paired_difference_statistics(pairs, macro=True, bootstrap_draws=200,
                                               permutation_draws=1000)
        b = stats.paired_difference_statistics(pairs, macro=True, bootstrap_draws=200,
                                               permutation_draws=1000)
        self.assertEqual(a, b)
        self.assertEqual(a["delta"], 0)  # micro would be -0.8.
        self.assertEqual(a["p_raw"], 1)

    @staticmethod
    def panel():
        rows = []
        for bench in stats.BENCHMARKS:
            n = 27 if bench == "bbh" else 4
            for index in range(n):
                for cell in stats.CELLS:
                    value = int(cell in (stats.CELLS[2], stats.CELLS[4]))
                    rows.append(dict(identity=f"{bench}-{index}", benchmark=bench,
                              task=f"t{index:02d}" if bench == "bbh" else bench,
                              cell_key=cell, correct=value))
        return rows

    def test_complete_family_and_membership(self):
        rows = self.panel()
        result = stats.compute(rows, expected_counts=dict(logiqa2=4, math500=4, bbh=27),
                               bootstrap_draws=100, permutation_draws=100)
        self.assertEqual(len(result["comparisons"]), 12)
        self.assertEqual(len(result["summaries"]), 15)
        for row in result["comparisons"]:
            self.assertEqual(row["delta"], 1)
            self.assertEqual(row["holm_family_n"], 12)
            self.assertGreaterEqual(row["p_holm"], row["p_raw"])
        with self.assertRaisesRegex(ValueError, "Unpaired|denominator"):
            stats.compute(rows[1:], expected_counts=dict(logiqa2=4, math500=4, bbh=27),
                          bootstrap_draws=100, permutation_draws=100)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            stats.compute(rows + rows[:1], expected_counts=dict(logiqa2=4, math500=4, bbh=27),
                          bootstrap_draws=100, permutation_draws=100)


if __name__ == "__main__":
    unittest.main()
