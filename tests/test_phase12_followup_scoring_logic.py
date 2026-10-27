"""Pure host tests. Native verifier fixtures are executed only by the sandbox."""
import ast
import json
from pathlib import Path
import unittest

from tflt.loopscope.phase12_followup_scoring_logic import (
    extract, score_zebra, autologi_request, autologi_synthetic_cases,
)
from tflt.loopscope import phase12_followup_scoring_autologi_runner as autologi_runner


class LogicScoringTests(unittest.TestCase):
    def setUp(self):
        self.row = {"identity": "synthetic/zebra", "answer_spec": {
            "kind": "zebra_grid", "columns": ["Name"], "houses": 2}}
        self.target = {"header": ["House", "Name"], "rows": [["1", "Ada"], ["2", "Bob"]]}

    def zebra(self, solution):
        raw = json.dumps({"solution": solution})
        return score_zebra(extract("zebralogic", self.row, raw), self.target, self.row)

    def test_zebra_native_house_mapping_case_strip_list_first(self):
        result = self.zebra({"House 2": {"Name": [" bob ", "wrong"]}, "House 1": {"Name": "ADA"}})
        self.assertTrue(result["correct"])
        self.assertEqual((result["correct_cells"], result["total_cells"]), (2, 2))
        first_is_wrong = self.zebra({"House 1": {"Name": ["wrong", "Ada"]}, "House 2": {"Name": "Bob"}})
        self.assertFalse(first_is_wrong["correct"])
        self.assertEqual(first_is_wrong["cell_accuracy"], .5)

    def test_zebra_partial_missing_malformed_and_bad_json(self):
        self.assertEqual(self.zebra({"House 1": {"Name": "Ada"}})["reason"], "missing_cell")
        self.assertEqual(self.zebra({"House 1": {"Name": 9}, "House 2": {"Name": "Bob"}})["reason"], "malformed_cell")
        decision = extract("zebralogic", self.row, 'reasoning {"solution": broken}')
        result = score_zebra(decision, self.target, self.row)
        self.assertFalse(result["correct"])
        self.assertTrue(result["completed"])
        self.assertEqual(result["total_cells"], 2)

    def test_zebra_last_complete_json_author_behavior(self):
        initial = '{"solution":{"House 1":{"Name":"Ada"},"House 2":{"Name":"Bob"}}}'
        final = '{"solution":{"House 1":{"Name":"wrong"}}}'
        decision = extract("zebralogic", self.row, initial + '\n' + final + '\n{"unfinished":')
        self.assertFalse(score_zebra(decision, self.target, self.row)["correct"])
        # Last complete malformed JSON is not rescued by the earlier answer.
        self.assertEqual(extract("zebralogic", self.row, initial + '\n{bad json}')["extraction_status"], "no_complete_json")

    def test_zebra_source_shape_error_is_not_model_incorrect(self):
        with self.assertRaises(ValueError):
            score_zebra({"extraction_status": "no_complete_json"},
                        {"header": ["House", "Wrong"], "rows": [["1", "Ada"]]}, self.row)

    def test_autologi_author_literal_order_and_fallbacks(self):
        examples = [
            ("[1,2] then {'x': 3}", {"x": 3}),
            ("```python\nanswer = [(1, 2), (3, 4)]\n```", [(1, 2), (3, 4)]),
            ('```json\n{"a": null}\n```', {"a": None}),
            ('```json\n{"a": true}\n```', {"a": True}),
        ]
        for raw, expected in examples:
            decision = extract("autologi", {}, raw)
            self.assertEqual(decision["extraction_status"], "ok")
            self.assertEqual(ast.literal_eval(decision["value"]), expected)
        self.assertEqual(extract("autologi", {}, "[1]\n```python\nnot valid code\n```")["extraction_status"], "extraction_failed")
        self.assertEqual(extract("autologi", {}, "```python\n__import__('os').system('false')\n```")["extraction_status"], "extraction_failed")

    def test_autologi_request_preserves_tuple_type_and_never_traverse(self):
        decision = extract("autologi", {}, "```python\n[(1, 2)]\n```")
        row = {"identity": "synthetic/tuple", "verifier": {"Inputs_Check_code": "pass", "Constraint_List_code": "pass",
                                                            "Traverse_code": "must not be copied"}}
        payload = autologi_request(decision, row)
        transported = json.loads(json.dumps(payload))
        self.assertIsInstance(ast.literal_eval(transported["candidate"])[0], tuple)
        self.assertNotIn("Traverse_code", payload["scoring_row"]["verifier"])

    def test_autologi_fixture_programs_static_only_and_no_host_execution(self):
        fixtures = autologi_synthetic_cases()
        self.assertEqual(sum(case["expected_reason"] == "passed" for case in fixtures), 2)
        for case in fixtures:
            for source in case["scoring_row"]["verifier"].values():
                ast.parse(source)
        source = Path(autologi_runner.__file__).read_text()
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        admission = ast.unparse(functions["_runtime_admission"])
        for requirement in ("PHASE12_ISOLATED_RUNNER", "REQUIRED_PYTHON", "linux", "/.dockerenv", "geteuid"):
            self.assertIn(requirement, admission)
        self.assertEqual(autologi_runner.REQUIRED_PYTHON, "3.12.14")
        body = functions["run_sandbox"].body
        # Before any signal setup or native execution, admission failure returns
        # an environment failure. The runner itself is never called on the host.
        self.assertIsInstance(body[2], ast.If)
        failed_result = ast.literal_eval(body[2].body[0].value.keys[0])
        self.assertEqual(failed_result, "score_status")
        self.assertEqual(body[2].body[0].value.values[0].value, "environment_failure")


if __name__ == "__main__":
    unittest.main()
