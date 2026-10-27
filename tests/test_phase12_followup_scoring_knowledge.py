"""Artificial completions only; no benchmark gold or model predictions."""
import ast
from pathlib import Path
import time
import unittest
import warnings

from tflt.loopscope import phase12_followup_scoring_knowledge as scoring


ROW4 = {"options": ["red", "green", "blue", "black"],
        "answer_spec": {"legal_labels": list("ABCD")}}
ROW10 = {"options": ["colour " + str(i) for i in range(10)],
         "answer_spec": {"legal_labels": list("ABCDEFGHIJ")}}


def _slow_worker(connection, kind, row, raw):
    time.sleep(10)


class KnowledgeScoringTests(unittest.TestCase):
    def aime(self, raw):
        return scoring.extract("aime2025", {}, raw)

    def super(self, raw, row=ROW4):
        return scoring.extract("supergpqa", row, raw)

    def test_aime_only_integer_explicit_commitments(self):
        cases = [(r"Reasoning yields \boxed{7}", 7), ("Final Answer: 007.", 7),
                 (r"\boxed{000}", 0), (r"\boxed{999}", 999),
                 ("Answer: 000007", 7), (r"Answer: $\boxed{007}$.", 7),
                 ("**Final Answer:** 007", 7)]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                decision = self.aime(raw)
                self.assertEqual(decision["extraction_status"], "ok")
                self.assertEqual(decision["value"], expected)
                self.assertTrue(scoring.score("aime2025", decision,
                                              {"canonical_answer": str(expected)}, {})["correct"])

    def test_aime_rejects_wrong_domains_and_naked_reasoning(self):
        for raw in ["We compute 7.", r"\boxed{-1}", r"\boxed{+7}", r"\boxed{7.0}",
                    r"\boxed{1/2}", r"\boxed{1000}", "Answer: 7 or 8", "Answer: 3, 4"]:
            with self.subTest(raw=raw):
                decision = self.aime(raw)
                self.assertNotEqual(decision["extraction_status"], "ok")
                self.assertFalse(scoring.score("aime2025", decision, "007", {})["correct"])

    def test_aime_last_box_and_multiple_final_consensus(self):
        self.assertEqual(self.aime(r"Intermediate \boxed{1}; finally \boxed{2}")["value"], 2)
        same = self.aime("Answer: 007\nFinal Answer: 7\n" + r"\boxed{007}")
        self.assertEqual(same["extraction_status"], "ok")
        for raw in ["Answer: 7\nFinal Answer: 8", "Answer: 7\n" + r"\boxed{8}",
                    "Answer: 7. Final Answer: 8."]:
            self.assertEqual(self.aime(raw)["extraction_status"], "ambiguous_final")
        damaged = self.aime(r"\boxed{7}; final \boxed{8")
        self.assertEqual(damaged["extraction_status"], "malformed_final_box")

    def test_super_primary_legal_labels_case_and_boxed(self):
        for raw, expected, row in [("Answer: b", "B", ROW4), (r"\boxed{\text{C}}", "C", ROW4),
                                   ("The final answer is (A).", "A", ROW4),
                                   ("Reasoning\n(J).", "J", ROW10)]:
            with self.subTest(raw=raw):
                actual = self.super(raw, row)["primary"]
                self.assertEqual(actual["extraction_status"], "ok")
                self.assertEqual(actual["value"], expected)
        out_of_domain = self.super("Answer: J")
        self.assertEqual(out_of_domain["primary"]["extraction_status"], "out_of_domain")
        self.assertEqual(out_of_domain["author_control"]["value"], "J")
        self.assertEqual(out_of_domain["divergence_reason"], "primary_per_item_legal_domain_author_global_A_J")

    def test_super_primary_unique_option_text_and_label_text(self):
        decision = self.super("Answer: ＧＲＥＥＮ.")
        self.assertEqual(decision["primary"]["value"], "B")
        same = self.super("Answer: (B) green\nFinal Answer: GREEN.")
        self.assertEqual(same["primary"]["extraction_status"], "ok")
        mismatch = self.super("Answer: (B) red")
        self.assertEqual(mismatch["primary"]["extraction_status"], "inconsistent_label_text")
        collision = {"options": ["Tea", "Ｔｅａ.", "coffee", "water"]}
        ambiguous = self.super("Answer: tea", collision)
        self.assertEqual(ambiguous["primary"]["extraction_status"], "ambiguous_option_text")
        explicit = self.super("Answer: (A)", collision)
        self.assertEqual(explicit["primary"]["value"], "A")
        parenthetical = {"options": ["(red)", "green", "blue", "black"]}
        for completion in ["Answer: (red)", r"\boxed{(red)}"]:
            self.assertEqual(self.super(completion, parenthetical)["primary"]["value"], "A")

    def test_super_primary_conflicts_without_earlier_letter_scan(self):
        for raw in ["Answer: A\nFinal Answer: B", "The answer is A. The answer is B.",
                    "Answer: A. Answer: B."]:
            result = self.super(raw)
            self.assertEqual(result["primary"]["extraction_status"], "ambiguous_final")
            self.assertIsNotNone(result["divergence_reason"])
        reasoning = self.super("A is a possibility considered earlier.\nStill undecided.")
        self.assertEqual(reasoning["primary"]["extraction_status"], "no_explicit_final")
        self.assertEqual(reasoning["author_control"]["value"], "A")
        self.assertEqual(reasoning["divergence_reason"],
                         "author_fulltext_or_line_prefix_fallback_without_explicit_final")
        scores = scoring.score("supergpqa", reasoning, {"answer_letter": "A"}, ROW4)
        self.assertFalse(scores["correct"])
        self.assertTrue(scores["author_control_correct"])

    def test_author_control_retains_source_case_and_priority(self):
        lower = self.super("Answer: b")
        self.assertEqual(lower["author_control"]["value"], "b")
        scores = scoring.score("supergpqa", lower, "B", ROW4)
        self.assertTrue(scores["correct"])
        self.assertFalse(scores["author_control_correct"])
        self.assertEqual(lower["divergence_reason"], "author_preserves_captured_label_case")
        last_line = self.super("Answer: A\nAnswer: B")
        self.assertEqual(last_line["author_control"]["value"], "B")
        first_pattern = self.super("Answer: B. The correct answer is A.")
        self.assertEqual(first_pattern["author_control"]["value"], "A")

    def test_author_five_shot_question_prefix_and_full_fallback(self):
        prefix = self.super("Answer: A\nQuestion: another invented continuation\nAnswer: B")
        self.assertEqual(prefix["author_control"]["value"], "A")
        self.assertEqual(prefix["author_control"]["route"], "five_shot_prefix_labels")
        full = self.super("No final commitment yet.\nQuestion: invented continuation\nAnswer: B")
        self.assertEqual(full["author_control"]["value"], "B")
        self.assertEqual(full["author_control"]["route"], "full_response_labels")

    def test_author_text_fallback_is_case_sensitive_and_exact(self):
        lower = self.super("The answer is green.")
        self.assertEqual(lower["author_control"]["value"], "B")
        upper = self.super("The answer is GREEN.")
        self.assertEqual(upper["primary"]["value"], "B")
        self.assertIsNone(upper["author_control"]["value"])

    def test_bounded_timeouts_and_engineering_error_are_distinct(self):
        started = time.monotonic()
        timeout = scoring._bounded("aime", {}, "Answer: 7", .05, worker=_slow_worker)
        self.assertEqual(timeout["extraction_status"], "OUTER_TIMEOUT")
        self.assertFalse(scoring.score("aime2025", timeout, "007", {})["correct"])
        self.assertLess(time.monotonic() - started, 3)
        error = scoring._bounded("unsupported_kind", {}, "", 5)
        self.assertEqual(error["extraction_status"], "PARSER_ERROR")
        self.assertIsNone(scoring.score("aime2025", error, "007", {})["correct"])
        self.assertEqual(scoring.AUTHOR_REGEX_SECONDS, 5)
        self.assertEqual(scoring.AUTHOR_OUTER_SECONDS, 125)
        self.assertEqual(scoring.PRIMARY_OUTER_SECONDS, 5)

    def test_owned_signal_wrapper_records_timeout_and_allows_next_pattern(self):
        scoring._AUTHOR_EVENTS.clear()
        result = scoring._author_safe_regex_search(r"(a+)+$", "a" * 200 + "!", _seconds=.03)
        self.assertIsNone(result)
        self.assertEqual(scoring._AUTHOR_EVENTS, ["regex_timeout"])
        self.assertIsNotNone(scoring._author_safe_regex_search("A", "A"))

    def test_pinned_author_scalar_asts_match_without_executing_source(self):
        reference = (Path(__file__).resolve().parents[2] /
                     "资产/数据/phase12/gate_a_followup_20261027T045509Z/package_final/scoring/"
                     "supergpqa_assets/author_eval_reference.py")
        if not reference.exists():
            self.skipTest("prepared pinned reference assets not present")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            source = ast.parse(reference.read_text())
        owned = ast.parse(Path(scoring.__file__).read_text())
        namespace = {"extract_option_labels": "_author_extract_option_labels",
                     "extract_option_content": "_author_extract_option_content",
                     "safe_regex_search": "_author_safe_regex_search"}

        class Namespace(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                node.name = namespace.get(node.name, node.name)
                return self.generic_visit(node)

            def visit_Name(self, node):
                node.id = namespace.get(node.id, node.id)
                return node

        for name in ("extract_option_labels", "extract_option_content"):
            original = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == name)
            port = next(node for node in owned.body if isinstance(node, ast.FunctionDef) and node.name == namespace[name])
            self.assertEqual(ast.dump(Namespace().visit(original)), ast.dump(port))


if __name__ == "__main__":
    unittest.main()
