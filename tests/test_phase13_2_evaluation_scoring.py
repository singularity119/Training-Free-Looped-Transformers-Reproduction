import unittest
from tflt.loopscope.phase13_2.evaluation_scoring import extract, prepare_predictions, resolve_reviews


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.panel = dict(identity="x", benchmark="gpqa_main", task="gpqa_main",
                          choice_labels=list("ABCD"), choices=["one", "two", "three", "four"])

    def test_strict_b_only_exact_last_line(self):
        for text, want in [("Reason\nFinal answer: (B)\n  ", "B"),
                           (" Final answer: (B)", None), ("Final answer: (E)", None),
                           ("Final answer: (B).", None), ("Answer: (B)", None)]:
            self.assertEqual(extract(dict(generated_text=text, truncated=False), self.panel)["prediction"], want)

    def test_semantic_reconsideration_requires_review(self):
        self.panel.update(benchmark="logiqa2", task="logiqa2")
        records = [dict(config_name="Native", identity="x", truncated=False,
                        generated_text="Answer: (A)\nWait, that is wrong.\nAnswer: (B)")]
        predictions, reviews = prepare_predictions(records, [self.panel], [dict(name="Native")])
        self.assertTrue(predictions[0]["needs_review"])
        with self.assertRaises(ValueError):
            resolve_reviews(predictions, reviews, {})
        resolved = resolve_reviews(predictions, reviews, {reviews[0]["review_id"]:
            dict(prediction="B", evidence="Answer: (B)", reason="final revised commitment")})
        self.assertEqual(resolved[0]["prediction"], "B")

    def test_semantic_literal_and_option_text(self):
        p = dict(benchmark="bbh", task="boolean_expressions")
        self.assertEqual(extract(dict(generated_text="So the answer is True.", truncated=False), p)["prediction"], "True")
        self.panel.update(benchmark="logiqa2", task="logiqa2")
        self.assertEqual(extract(dict(generated_text="Answer: two", truncated=False), self.panel)["prediction"], "B")
        self.assertTrue(extract(dict(generated_text="Answer: (B)", truncated=True), self.panel)["needs_review"])


if __name__ == "__main__":
    unittest.main()
