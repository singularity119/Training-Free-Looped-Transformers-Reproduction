"""Host-safe tests only. No runner import, pickle decoding or candidate execution."""
import ast
import json
from pathlib import Path
import unittest

from tflt.loopscope.phase12_followup_scoring_lcb import (
    RULE_VERSION, extract, prepare_request, synthetic_fixtures,
)


class LiveCodeBenchExtractionTests(unittest.TestCase):
    def test_author_generic_chat_uses_last_two_fence_lines(self):
        raw = "old\n```python\nprint(0)\n```\nreason\n```python\nprint(2)\n```"
        self.assertEqual(extract({}, raw)["code"], "print(2)")
        self.assertEqual(extract({}, "```python\nprint(2)")["status"], "empty_code")
        self.assertEqual(extract({}, "print(2)")["status"], "empty_code")
        self.assertEqual(extract({}, "```\n\n```")["status"], "empty_code")
        # Exact author semantics: inline fences are whole delimiter lines.
        self.assertEqual(extract({}, "before ```python\n x=1 \nafter ```")["code"], " x=1 ")

    def test_requests_preserve_opaque_private_payload(self):
        row = {"identity": "synthetic/opaque", "public_test_cases": [],
               "private_test_cases": "deliberately-not-decodable-on-host", "metadata": {}}
        request = prepare_request(extract({}, "```python\nprint(2)\n```"), row)
        self.assertEqual(request["scoring_row"], row)
        self.assertEqual(request["per_case_seconds"], 6)
        self.assertEqual(request["decision"]["rule_version"], RULE_VERSION)
        self.assertEqual(json.loads(json.dumps(request)), request)
        request["scoring_row"]["metadata"]["extra"] = 1
        self.assertEqual(row["metadata"], {})

    def test_synthetic_stdin_and_functional_requests(self):
        requests = synthetic_fixtures()
        self.assertEqual(len(requests), 8)
        self.assertEqual(len({r["identity"] for r in requests}), 8)
        self.assertTrue(all(r["scoring_row"]["engineering_synthetic"] for r in requests))
        self.assertEqual(requests[0]["scoring_row"]["metadata"]["func_name"], None)
        self.assertEqual(requests[1]["scoring_row"]["metadata"]["func_name"], "sumTwo")
        self.assertEqual(requests[-1]["decision"]["status"], "empty_code")

    def test_runner_syntax_without_import_or_execution(self):
        runner = Path(__file__).resolve().parents[1] / "src/tflt/loopscope/phase12_followup_scoring_lcb_runner.py"
        source = runner.read_text()
        tree = ast.parse(source)
        self.assertIn("sys.version_info[:3] != (3, 11, 14)", source)
        self.assertIn("require_isolation", {n.name for n in tree.body if isinstance(n, ast.FunctionDef)})
        self.assertIn("decoded_sample", {n.name for n in tree.body if isinstance(n, ast.FunctionDef)})


if __name__ == "__main__":
    unittest.main()
