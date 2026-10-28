"""User-reduced, outcome-blind population with exact original raw reuse keys."""
from collections import Counter
import copy
import json
import random
import unittest

from tflt.loopscope import phase12_followup_acquisition as acquisition
from tflt.loopscope import phase12_followup_population as population


def full_artificial_inputs():
    rows = []
    for benchmark in acquisition.BENCHMARKS:
        for index in range(acquisition.COUNTS[benchmark]):
            row = {"identity": "synthetic/" + benchmark + "/" + str(index),
                   "benchmark": "livecodebench_v5" if benchmark == "livecodebench" else benchmark,
                   "task": "synthetic-only", "user_message": "Artificial prompt without labels.",
                   "canonical_index": len(rows)}
            if benchmark == "livecodebench":
                row["system_message"] = "Artificial author system instruction."
            if benchmark == "supergpqa":
                row["qwen_alignment"] = {"prepared_shots": 5, "prepared_cot": True}
            rows.append(row)
    return rows


class FollowupPopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = full_artificial_inputs()
        cls.plan = population.build_plan(cls.rows)
        cls.expected = population.schedule_for_plan(cls.rows, cls.plan)

    def test_uniform_blind_sample_is_reproducible_and_separate_per_benchmark(self):
        again = population.build_plan(self.rows)
        self.assertEqual(self.plan, again)
        plan = json.loads(json.dumps(self.plan))
        self.assertIs(population.validate_plan(plan, self.rows), plan)
        expected_auto = sorted(random.Random(population.BENCHMARK_SEEDS["autologi"]).sample(range(2458), 1000))
        super_start = 2458 + 30 + 1000 + 167
        expected_super = sorted(random.Random(population.BENCHMARK_SEEDS["supergpqa"]).sample(
            range(super_start, 30184), 1000))
        self.assertNotEqual(population.BENCHMARK_SEEDS["autologi"], population.BENCHMARK_SEEDS["supergpqa"])
        self.assertEqual(plan["selected_indices"][:1000], expected_auto)
        self.assertEqual(plan["selected_indices"][-1000:], expected_super)
        # Prompt wording and run-status metadata are not selection inputs.
        changed = [dict(row, user_message="Different artificial prompt", completed=True) for row in self.rows]
        self.assertEqual(population.build_plan(changed)["selected_indices"], plan["selected_indices"])

    def test_reduced_counts_and_complete_unreduced_benchmarks(self):
        self.assertEqual(len(self.rows), 30184)
        self.assertEqual(len(self.plan["selected_indices"]), 3197)
        self.assertEqual(len(self.expected), 17035)
        self.assertEqual(Counter(item["cell_key"] for item in self.expected),
                         {cell: 3407 for cell in acquisition.CELLS})
        counts = Counter(item["benchmark"] for item in self.expected)
        self.assertEqual(counts, {"autologi": 5000, "aime2025": 1200,
                                  "zebralogic": 5000, "livecodebench": 835, "supergpqa": 5000})
        selected = set(self.plan["selected_indices"])
        self.assertTrue(set(range(2458, 2458 + 30 + 1000 + 167)) <= selected)
        self.assertEqual(len(selected & set(range(2458))), 1000)

    def test_seed_and_raw_identity_are_exact_subsets_of_original_full_schedule(self):
        # This compares the complete reduced matrix to the old160370 planner.
        # Renumbering the selected rows would fail for almost every saved raw.
        old = {acquisition.key(item): item for item in acquisition.schedule(self.rows)}
        for item in self.expected:
            self.assertEqual(item, old[acquisition.key(item)])
            self.assertEqual(item["seed"], 20261026 + 64 * item["canonical_index"] + item["rollout_index"])
            self.assertEqual(self.rows[item["canonical_index"]]["identity"], item["identity"])
        self.assertTrue(any(item["canonical_index"] > 30000 for item in self.expected))
        aime = [item for item in self.expected if item["benchmark"] == "aime2025"]
        self.assertEqual({item["rollout_index"] for item in aime}, set(range(8)))
        self.assertEqual(len({item["seed"] for item in aime}), 240)
        self.assertTrue(all(item["max_new_tokens"] == 38912 for item in aime))

    def test_complete_revised_matrix_validation_does_not_require_old64(self):
        lookup = population.validate_expected(self.rows, self.expected, self.plan)
        self.assertEqual(len(lookup), 3197)
        self.assertEqual(set(lookup), set(self.plan["selected_identities"]))
        with self.assertRaisesRegex(ValueError, "complete frozen reduced matrix"):
            population.validate_expected(self.rows, self.expected[:-1], self.plan)
        duplicate = self.expected[:-1] + [self.expected[0]]
        with self.assertRaisesRegex(ValueError, "complete frozen reduced matrix"):
            population.validate_expected(self.rows, duplicate, self.plan)
        changed = [dict(item) for item in self.expected]
        changed[0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "complete frozen reduced matrix"):
            population.validate_expected(self.rows, changed, self.plan)

    def test_plan_cannot_silently_change_sample_seed_identity_or_denominator(self):
        modifications = (
            {"selection_seed": 20261030}, {"expected_n": 160370},
            {"rollouts_per_question": {**population.ROLLOUTS, "aime2025": 64}},
            {"scientific_scope": "FULL_OFFICIAL_SUITE"}, {"target_gold_loaded": True},
            {"aime_metric": "pass@8"},
            {"selected_indices": list(reversed(self.plan["selected_indices"]))},
        )
        for update in modifications:
            with self.subTest(update=list(update)), self.assertRaises(ValueError):
                population.validate_plan({**self.plan, **update}, self.rows)
        identity_changed = copy.deepcopy(self.plan)
        identity_changed["selected_identities"][0] = "a different unique identity"
        with self.assertRaisesRegex(ValueError, "canonical index"):
            population.validate_plan(identity_changed, self.rows)
        with self.assertRaisesRegex(ValueError, "selection seed"):
            population.build_plan(self.rows, seed=12)

    def test_scope_discloses_reduction_and_old_extras_retention(self):
        self.assertEqual(self.plan["scientific_scope"], "USER_REDUCED_EXPLORATORY_SUBSAMPLE")
        self.assertIn("correct_count/240", self.plan["aime_metric"])
        self.assertIn("not pass@8", self.plan["aime_metric"])
        self.assertIn("user revision", self.plan["report_alignment"])
        self.assertIn("archive outside-plan extras", self.plan["extras_policy"])
        self.assertNotEqual(self.plan["expected_n"], 42915)
        self.assertNotEqual(self.plan["expected_n"], 160370)


if __name__ == "__main__":
    unittest.main()
