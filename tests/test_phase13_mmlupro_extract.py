"""Synthetic-only checks; no benchmark outputs or answers are opened."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mmlupro_extract", ROOT / "scripts/loopscope/phase13_mmlupro_extract.py")
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


class ExtractTests(unittest.TestCase):
    choices = ["option text " + str(i) for i in range(10)]

    def prediction(self, text, choices=None, truncated=False):
        result = extract.auto(text, self.choices if choices is None else choices, truncated)
        return result and result["prediction"]

    def test_actual_option_range_and_text_mapping(self):
        self.assertEqual(self.prediction("Final answer: **(j)**"), "J")
        self.assertEqual(self.prediction("Final answer: option text 9"), "J")
        self.assertEqual(self.prediction(r"\boxed{\mathrm{J}}"), "J")
        self.assertIsNone(self.prediction("Final answer: J", self.choices[:5]))
        self.assertIsNone(self.prediction("Final answer: Z"))
        with self.assertRaises(ValueError):
            extract.auto("A", ["one"], False)

    def test_conflicts_retractions_and_duplicate_text(self):
        self.assertIsNone(self.prediction("Final answer: J. option text 0"))
        self.assertIsNone(self.prediction("Final answer: A\nActually I revise my answer.\nFinal answer: J"))
        self.assertIsNone(self.prediction("Final answer: J\nActually, let me reconsider"))
        self.assertIsNone(self.prediction("Final answer: duplicate", ["duplicate", "duplicate"]))
        self.assertEqual(self.prediction("Final answer: J\nFinal answer: J"), "J")

    def test_truncation_is_review_not_automatic_rejection(self):
        self.assertEqual(self.prediction("Final answer: J", truncated=True), "J")
        self.assertIsNone(self.prediction("Unfinished reasoning\nJ", truncated=True))
        row = dict(identity="synthetic", choices=self.choices)
        raw = dict(identity="synthetic", choices=self.choices, choice_labels=list("ABCDEFGHIJ"),
                   raw_completion="Final answer: J", truncated=True, target_gold_loaded=False)
        prediction, review = extract.extract_record(raw, row, "R00000")
        self.assertIsNone(prediction["prediction"])
        self.assertEqual(prediction["auto_candidate"]["prediction"], "J")
        self.assertEqual(prediction["source"], "pending_review")
        self.assertNotIn("identity", review)
        self.assertNotIn("group_id", review)
        self.assertEqual(prediction["s2"]["predicted_label"], "J")

    def test_s2_keeps_independent_historical_semantics(self):
        parse = extract.extract_mmlupro_s2
        self.assertEqual(parse("Final answer: J\nFinal answer: j", 10)["predicted_label"], "J")
        self.assertEqual(parse("Final answer: A\nFinal answer: J", 10)["extraction_status"], "conflict")
        self.assertEqual(parse("Final answer: A\nFinal answer: J", 5)["extraction_status"], "out_of_range")
        self.assertEqual(parse("Final answer: **J**", 10)["extraction_status"], "no_match")


if __name__ == "__main__":
    unittest.main()
