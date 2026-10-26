import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from tflt.loopscope.phase12_data import NATIVE_SPECS
from tflt.loopscope.phase12_scoring import (
    GoldParseError, _bounded_math, extract, math_versions, score,
)


def delayed_worker(connection, gold, pred):
    time.sleep(10)


def bbh(spec):
    return {"benchmark": "bbh", "answer_spec": spec}


MATH = {"benchmark": "math500", "answer_spec": {"kind": "boxed_math"}}
LOGIQA = {"benchmark": "logiqa2", "answer_spec": {"kind": "choice", "labels": list("ABCD")}}
CHOICE = bbh({"kind": "native_choice", "options": [
    {"label": "A", "text": "Tea &amp; cake"}, {"label": "B", "text": "Coffee"},
]})


class Phase12ScoringTests(unittest.TestCase):
    def test_logiqa_uses_only_prescribed_final(self):
        for text in ["B is plausible", "Final answer: (B)", "So the answer is (B)."]:
            self.assertEqual(extract(LOGIQA, text)["extraction_status"], "no_explicit_final")
        answer = extract(LOGIQA, "Reason about A.\nAnswer: (B)")
        self.assertTrue(score(answer, "B", LOGIQA)["correct"])
        self.assertEqual(extract(LOGIQA, "Answer: (A)\nAnswer: (B)")["extraction_status"], "ambiguous_final")
        self.assertEqual(extract(LOGIQA, "Answer: (A)\nAnswer: (E)")["extraction_status"], "ambiguous_final")
        self.assertEqual(extract(LOGIQA, "Answer: (A). ")["extraction_status"], "invalid_answer")

    def test_typed_final_consistency_and_letter_text(self):
        result = extract(CHOICE, "Reason. So the answer is (A).\nAnswer: Ｔｅａ & cake.")
        self.assertEqual(result["extraction_status"], "ok")
        self.assertTrue(score(result, "(A)", CHOICE)["correct"])
        self.assertEqual(extract(CHOICE, "Answer: (A) Coffee")["extraction_status"], "ambiguous_letter_text")
        self.assertEqual(extract(CHOICE, "Answer: (A)\nFinal answer: (B).")["extraction_status"], "ambiguous_final")
        self.assertEqual(extract(CHOICE, "Reason. So the answer is (A). So the answer is (B).")
                         ["extraction_status"], "ambiguous_final")
        self.assertEqual(extract(CHOICE, "Reason. So the answer is (A). So the answer is Tea & cake.")
                         ["extraction_status"], "ok")

    def test_choice_collisions_and_unmatched_text(self):
        collision = bbh({"kind": "native_choice", "options": [
            {"label": "A", "text": "Tea"}, {"label": "B", "text": "Ｔｅａ."}]})
        explicit = extract(collision, "Answer: (A)")
        self.assertTrue(score(explicit, "(A)", collision)["correct"])
        self.assertEqual(extract(collision, "Answer: tea")["extraction_status"], "ambiguous_option_text")
        self.assertEqual(score(explicit, "tea", collision)["verification_status"], "source_target_ambiguous")
        unmatched = extract(CHOICE, "So the answer is missing full name.")
        self.assertEqual(unmatched["kind"], "text")
        self.assertTrue(score(unmatched, "Missing Full Name.", CHOICE)["correct"])
        self.assertFalse(score(unmatched, "(A)", CHOICE)["correct"])

    def test_native_types_preserve_case_and_order(self):
        cases = {
            "boolean_expressions": ("True.", "True"), "causal_judgement": ("Yes.", "Yes"),
            "formal_fallacies": ("invalid", "invalid"), "navigate": ("No", "No"),
            "sports_understanding": ("yes.", "yes"), "web_of_lies": ("No.", "No"),
            "multistep_arithmetic_two": ("+0042.", "42"), "object_counting": ("007", "7"),
            "dyck_languages": ("] ) }", "] ) }"), "word_sorting": ("pear  apple", "pear apple"),
        }
        self.assertEqual(set(cases), set(NATIVE_SPECS))
        for task, (payload, target) in cases.items():
            row = bbh(NATIVE_SPECS[task])
            with self.subTest(task=task):
                self.assertTrue(score(extract(row, "So the answer is " + payload), target, row)["correct"])
        row = bbh(NATIVE_SPECS["sports_understanding"])
        self.assertEqual(extract(row, "Answer: Yes")["extraction_status"], "invalid_answer")
        row = bbh(NATIVE_SPECS["word_sorting"])
        self.assertFalse(score(extract(row, "Answer: pear apple"), "apple pear", row)["correct"])

    def test_final_box_boundary(self):
        self.assertEqual(extract(MATH, r"\boxed{1}; final \boxed{2}")["value"], r"\boxed{2}")
        for raw in ["4", r"\fbox{4}", r"\boxed{4", r"\boxed{1}; final \boxed{2"]:
            self.assertNotEqual(extract(MATH, raw)["extraction_status"], "ok")

    def test_outer_timeout_stops_worker_and_preserves_failure(self):
        started = time.monotonic()
        result = _bounded_math("1", r"\boxed{1}", timeout=0.05, worker=delayed_worker)
        self.assertEqual(result, {"correct": False, "verification_status": "OUTER_TIMEOUT"})
        self.assertLess(time.monotonic() - started, 3)

    def test_separate_synthetic_cli_preserves_failed_denominator(self):
        script = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase12_score.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {**LOGIQA, "identity": "artificial/1", "engineering_synthetic": True}
            (root / "inputs.jsonl").write_text(json.dumps(row) + "\n")
            records = [{"identity": row["identity"], "cell_key": "native", "raw_completion": "Answer: (B)"},
                       {"identity": row["identity"], "cell_key": "loop_k2", "raw_completion": None}]
            (root / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            subprocess.run([sys.executable, str(script), "extract", "--inputs", str(root / "inputs.jsonl"),
                            "--raw", str(root / "raw.jsonl"), "--output", str(root / "extracted.jsonl")],
                           check=True, capture_output=True, text=True)
            (root / "gold.jsonl").write_text(json.dumps({"identity": row["identity"], "target": "B"}) + "\n")
            subprocess.run([sys.executable, str(script), "score", "--synthetic",
                            "--inputs", str(root / "inputs.jsonl"), "--gold", str(root / "gold.jsonl"),
                            "--extracted", str(root / "extracted.jsonl"), "--output", str(root / "scored.jsonl")],
                           check=True, capture_output=True, text=True)
            scored = [json.loads(line) for line in (root / "scored.jsonl").read_text().splitlines()]
            self.assertEqual(len(scored), 2)
            self.assertEqual([r["score"]["correct"] for r in scored], [True, False])

    @unittest.skipUnless(importlib.util.find_spec("math_verify"), "frozen MATH dependencies not installed")
    def test_real_math_library_frozen_semantics(self):
        math_versions()
        cases = [
            (r"\frac{1}{2}", r"\boxed{0.5}", True),
            (r"(x+1)^2", r"\boxed{x^2+2*x+1}", True),
            (r"\{1,2\}", r"\boxed{\{2,1\}}", True),
            (r"[0,1)", r"\boxed{[0,1)}", True),
            (r"x+1", r"\boxed{y+1}", False),
            (r"1", r"\boxed{\{1,2\}}", False),
            (r"2", r"\boxed{1}; final \boxed{2}", True),
        ]
        for target, completion, expected in cases:
            with self.subTest(target=target, completion=completion):
                actual = score(extract(MATH, completion), target, MATH)
                self.assertEqual(actual["verification_status"], "PARSED")
                self.assertEqual(actual["correct"], expected)
        with self.assertRaises(GoldParseError):
            score(extract(MATH, r"\boxed{1}"), "", MATH)
        with self.assertRaises(GoldParseError):
            score(extract(MATH, "No answer"), "", MATH)


if __name__ == "__main__":
    unittest.main()
