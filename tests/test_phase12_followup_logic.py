import unittest

from tflt.loopscope.phase12_followup_logic import (
    autologi_records, extract_last_complete_json, parse_autologi_arrangement,
    validate_pair, zebra_grid_records, zebra_grid_synthetic_score,
)


class FollowupLogicTests(unittest.TestCase):
    def test_autologi_keeps_native_language_and_seals_code(self):
        source = {"idx": 1, "prompt": "Arrange two names.", "question": "Names",
                  "logi_constraints": "One before the other", "input_format": "list",
                  "example": "['A', 'B']", "code": {"Inputs_Check_code": "def inputs_check(x): pass"},
                  "lang": "zh_cn", "group_id": 3}
        inputs, scoring, examples = autologi_records([source], "en")
        self.assertEqual(inputs[0]["lang"], "zh_cn")
        self.assertEqual(inputs[0]["normalized_language"], "en")
        self.assertEqual(inputs[0]["user_message"], source["prompt"])
        self.assertNotIn("code", inputs[0])
        self.assertEqual(scoring[0]["verifier"], source["code"])
        self.assertEqual(examples[0]["kind"], "native_format_example_not_gold")
        self.assertEqual(validate_pair(inputs, scoring)["n"], 1)

    def test_autologi_native_literal_boundaries(self):
        self.assertEqual(parse_autologi_arrangement('Reasoning\n```json\n["A", "B"]\n```')["value"], ["A", "B"])
        self.assertEqual(parse_autologi_arrangement('Final {"x": true}')["value"], {"x": True})
        self.assertEqual(parse_autologi_arrangement('```python\ninputs = [1, 2]\n```')["value"], [1, 2])
        self.assertEqual(parse_autologi_arrangement('No arrangement')["status"], "extraction_failed")
        self.assertEqual(parse_autologi_arrangement('```python\n__import__("os").system("echo forbidden")\n```')["status"], "extraction_failed")

    def test_zebra_uses_public_blank_structure(self):
        public = {"id": "synthetic", "puzzle": "Two houses.", "size": "2*1",
                  "solution": {"header": ["House", "Name"], "rows": [["___", "___"], ["___", "___"]]}}
        sealed = {**public, "solution": {"header": ["House", "Name"], "rows": [["1", "Alpha"], ["2", "Beta"]]},
                  "created_at": "synthetic"}
        inputs, scoring = zebra_grid_records([public], [sealed], "{puzzle}\n{json_template}")
        self.assertNotIn("Alpha", inputs[0]["user_message"])
        self.assertNotIn("solution", inputs[0])
        self.assertEqual(scoring[0]["target"], sealed["solution"])

    def test_zebra_native_json_and_full_grid_metric(self):
        raw = 'Reasoning. {"solution":{"House 1":{"Name":"alpha"},"House 2":{"Name":" BETA "}}}'
        gold = {"header": ["House", "Name"], "rows": [["1", "Alpha"], ["2", "Beta"]]}
        parsed = extract_last_complete_json(raw)
        self.assertTrue(zebra_grid_synthetic_score(parsed, gold)["solved"])
        parsed["solution"]["House 2"]["Name"] = "wrong"
        result = zebra_grid_synthetic_score(parsed, gold)
        self.assertEqual(result["correct_cells"], 1)
        self.assertFalse(result["solved"])
        self.assertIsNone(extract_last_complete_json("No JSON"))


if __name__ == "__main__":
    unittest.main()
