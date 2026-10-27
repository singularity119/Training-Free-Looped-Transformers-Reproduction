import copy
import json
from pathlib import Path
import unittest

from tflt.loopscope.phase12_qwen_alignment import aime_rollout_identities, render_supergpqa, validate_proposal


class QwenAlignmentTests(unittest.TestCase):
    def test_64_distinct_rollouts_for_every_original_question(self):
        rows = [{"identity": f"aime2025/synthetic/{i}", "task": "AIME2025-I", "source_id": i,
                 "source_index": i} for i in range(2)]
        expanded = aime_rollout_identities(rows)
        self.assertEqual(len({row["rollout_id"] for row in expanded}), 128)
        for row in rows:
            group = [item for item in expanded if item["identity"] == row["identity"]]
            self.assertEqual([item["rollout_index"] for item in group], list(range(64)))
            self.assertTrue(group[0]["rollout_id"].endswith("rollout-000"))
            self.assertTrue(group[-1]["rollout_id"].endswith("rollout-063"))

    def test_author_template_math_and_native_option_order_preserved(self):
        row = {"identity": "super/synthetic/1", "problem": "A synthetic question with {x}.",
               "options": ["green", "blue"], "user_message": "old zero shot", "source_index": 7}
        result = render_supergpqa(row, "Author demonstrations use {{a+b}}.\nQuestion:\n{}\nAnswer: Let's think step by step.")
        self.assertIn("{a+b}", result["user_message"])
        self.assertIn("{x}.\nA) green\nB) blue", result["user_message"])
        self.assertEqual(result["options"], row["options"])
        self.assertEqual(result["identity"], row["identity"])
        self.assertEqual(row["user_message"], "old zero shot")

    def test_unknown_counts_do_not_become_one_or_effective_sampling(self):
        path = Path(__file__).resolve().parents[1] / "configs/loopscope/phase12_qwen_alignment_proposal.json"
        proposal = json.loads(path.read_text())
        validate_proposal(proposal)
        changed = copy.deepcopy(proposal)
        changed["datasets"]["livecodebench"]["rollouts_per_question"] = 1
        with self.assertRaisesRegex(ValueError, "implicit default"):
            validate_proposal(changed)
        self.assertEqual(proposal["datasets"]["supergpqa"]["report_context"], "3.3 pre-training Base evaluation")
        self.assertIsNone(proposal["effective_sampling_parameters"])


if __name__ == "__main__":
    unittest.main()
