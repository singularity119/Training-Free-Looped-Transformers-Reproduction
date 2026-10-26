import unittest

from tflt.loopscope.phase12_data import (
    NATIVE_SPECS, bbh_examples, choice_identity, explicit_final_payload,
    native_options, native_payload, normalize_option_text, logiqa_identity,
)


class Phase12DataTests(unittest.TestCase):
    def test_repeated_native_id_keeps_two_distinct_rows(self):
        rows = [{"source_id": 7, "source_index": 0, "question": "first"},
                {"source_id": 7, "source_index": 1, "question": "second"}]
        prepared = [{**row, "identity": logiqa_identity(row["source_id"], row["source_index"])} for row in rows]
        self.assertEqual(len(prepared), 2)
        self.assertEqual([r["source_id"] for r in prepared], [7, 7])
        self.assertEqual(len({r["identity"] for r in prepared}), 2)
        self.assertEqual([r["question"] for r in prepared], ["first", "second"])

    def test_native_demo_body_and_questions(self):
        text = "canary\n-----\nInstruction\n\nQ: q1\nA: a1\n\nQ: q2\nA: a2\n\nQ: q3\nA: a3\n"
        body, examples = bbh_examples(text)
        self.assertNotIn("canary", body)
        self.assertEqual([e["question"] for e in examples], ["q1", "q2", "q3"])

    def test_uniform_options_and_html(self):
        options = native_options("Choose\n(A) salt &amp; pepper\n(B) tea\n(C) coffee")
        for payload in ["(A)", "(A).", "salt & pepper", "ＳＡＬＴ &amp; PEPPER.", "(A) salt & pepper"]:
            self.assertEqual(choice_identity(payload, options), {"status": "ok", "kind": "option", "value": "A"})
        self.assertEqual(choice_identity("(A) tea", options)["status"], "ambiguous_letter_text")
        self.assertEqual(choice_identity("herbal drink", options), {"status": "ok", "kind": "text", "value": "herbal drink"})
        self.assertEqual(normalize_option_text("  Tea. "), "tea")

    def test_normalization_collision_is_ambiguous(self):
        options = [{"label": "A", "text": "Tea"}, {"label": "B", "text": "Ｔｅａ."}]
        self.assertEqual(choice_identity("(A)", options), {"status": "ok", "kind": "option", "value": "A"})
        self.assertEqual(choice_identity("(A) Tea", options), {"status": "ok", "kind": "option", "value": "A"})
        self.assertEqual(choice_identity("tea", options)["status"], "ambiguous_option_text")

    def test_final_markers_do_not_scan_reasoning(self):
        self.assertEqual(explicit_final_payload("A and B are plausible.")["status"], "no_explicit_final")
        self.assertEqual(explicit_final_payload("Reason about A.\nAnswer: (B)"), {"status": "ok", "value": "(B)"})
        self.assertEqual(explicit_final_payload("Answer: (A)\nFinal answer: (B)")["status"], "ambiguous_final")
        self.assertEqual(explicit_final_payload("Reasoning completed. So the answer is (B)."), {"status": "ok", "value": "(B)."})

    def test_every_native_nonchoice_type(self):
        cases = {
            "boolean_expressions": ("True.", "True", "yes"),
            "causal_judgement": ("No", "No", "invalid"),
            "formal_fallacies": ("valid", "valid", "true"),
            "navigate": ("Yes", "Yes", "True"),
            "sports_understanding": ("yes", "yes", "Yes"),
            "web_of_lies": ("No", "No", "maybe"),
            "multistep_arithmetic_two": ("-42.", "-42", "4.2"),
            "object_counting": ("12", "12", "-1"),
            "dyck_languages": ("] ) }", "] ) }", "[ ]"),
            "word_sorting": ("apple  pear plum", "apple pear plum", "apple, pear"),
        }
        self.assertEqual(set(cases), set(NATIVE_SPECS))
        for task, (positive, expected, negative) in cases.items():
            with self.subTest(task=task):
                self.assertEqual(native_payload(positive, NATIVE_SPECS[task]), {"status": "ok", "value": expected})
                self.assertEqual(native_payload(negative, NATIVE_SPECS[task])["status"], "invalid_answer")


if __name__ == "__main__":
    unittest.main()
