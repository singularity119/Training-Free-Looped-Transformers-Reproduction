"""Prompt representative selection stays independent of labels and row order."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("prepare_preflight_inputs", Path(__file__).parents[1]
    / "scripts/loopscope/phase13_2/prepare_preflight_inputs.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": True, "add_generation_prompt": True,
                          "enable_thinking": False, "return_dict": False}
        assert messages[0]["role"] == "user"
        return [1] * (len(messages[0]["content"]) + 3)


class PreflightInputTests(unittest.TestCase):
    def test_actual_template_length_and_deterministic_extrema(self):
        rows = [{"identity": identity, "benchmark": "sample", "stratum": "sample",
                 "target_gold_loaded": False, "user_message": content}
                for identity, content in (("c", "long"), ("b", "x"), ("a", "x"))]
        measured = module.measure_rows(rows, FakeTokenizer())
        selected = module.select_representatives(measured)
        self.assertEqual([(r["identity"], r["prompt_tokens"], r["selection_roles"])
                          for r in selected], [("a", 4, ["shortest"]), ("c", 7, ["longest"])])
        self.assertEqual(selected, module.select_representatives(
            module.measure_rows(list(reversed(rows)), FakeTokenizer())))
        self.assertNotIn("input_ids", selected[0])
        self.assertEqual(module.length_stats(measured)["p95"], 7)

    def test_label_bearing_row_fails_before_tokenization(self):
        with self.assertRaisesRegex(ValueError, "non-prompt-only"):
            module.measure_rows([{"identity": "a", "benchmark": "sample", "gold": "B",
                                  "target_gold_loaded": False, "user_message": "hi"}], None)

    def test_one_row_has_both_roles_without_duplicate(self):
        selected = module.select_representatives([
            {"identity": "a", "benchmark": "sample", "prompt_tokens": 7}])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["selection_roles"], ["shortest", "longest"])

    def test_answer_metadata_preserves_task_schema(self):
        base = {"benchmark": "sample", "stratum": "sample", "user_message": "question",
                "target_gold_loaded": False}
        rows = [
            {**base, "identity": "mmlu", "options": ["one", "two", "three"]},
            {**base, "identity": "gpqa", "choices": ["one", "two"],
             "choice_labels": ["A", "B"]},
            {**base, "identity": "bbh_choice", "answer_spec": {
                "kind": "choice", "labels": ["A", "B", "C", "D", "E"]}},
            {**base, "identity": "boolean", "answer_spec": {
                "kind": "literal", "values": ["False", "True"]}},
            {**base, "identity": "bbh_native", "answer_spec": {
                "kind": "native_choice", "options": [
                    {"label": "A", "text": "first"}, {"label": "B", "text": "second"}]}},
        ]
        measured = {row["identity"]: row for row in module.measure_rows(rows, FakeTokenizer())}
        self.assertEqual(measured["mmlu"]["option_count"], 3)
        self.assertEqual(measured["mmlu"]["allowed_letters"], "ABC")
        self.assertEqual(measured["gpqa"]["option_count"], 2)
        self.assertEqual(measured["gpqa"]["choice_labels"], ["A", "B"])
        self.assertEqual(measured["gpqa"]["allowed_letters"], "AB")
        self.assertEqual(measured["bbh_choice"]["allowed_letters"], "ABCDE")
        self.assertEqual(measured["boolean"]["answer_spec"], rows[3]["answer_spec"])
        self.assertNotIn("allowed_letters", measured["boolean"])
        self.assertEqual(measured["bbh_native"]["option_count"], 2)
        self.assertEqual(measured["bbh_native"]["allowed_letters"], "AB")


if __name__ == "__main__":
    unittest.main()
