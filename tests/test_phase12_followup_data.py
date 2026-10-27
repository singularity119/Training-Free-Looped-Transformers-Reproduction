import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tflt.loopscope.phase12_followup_data import SUITES, assemble, validate_pair, verify_package


class FollowupPackageTests(unittest.TestCase):
    def fixture(self, root):
        for suite in SUITES:
            folder = root / suite
            folder.mkdir()
            rows = [{"identity": f"{suite}/{i}", "benchmark": suite, "task": suite,
                     "source_id": 8, "source_index": i, "split": "test", "language": "en",
                     "user_message": "Solve the synthetic example.", "problem": "same native problem\u2028continuation",
                     "answer_spec": {"kind": "text"}} for i in range(2)]
            (folder / "inference.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            gold = [{"identity": row["identity"], "target": "synthetic target"} for row in rows]
            (folder / "scoring.jsonl").write_text("".join(json.dumps(row) + "\n" for row in gold))
            (folder / "examples.jsonl").write_text("")
            (folder / "source_metadata.json").write_text(json.dumps({"synthetic": True}))

    def test_native_duplicates_and_complete_reread(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "sources"
            source.mkdir()
            self.fixture(source)
            package = root / "package"
            metadata, audit = assemble(source, package)
            self.assertEqual([item["n"] for item in metadata["suites"]], [2] * 5)
            self.assertEqual(len(audit["suite_checks"][SUITES[0]]["duplicates"]["exact"]), 1)
            reread = root / "reread"
            shutil.copytree(package, reread)
            result = verify_package(reread, package)
            self.assertEqual(result["total"], 10)
            self.assertEqual(len(result["direct_compared_files"]), 22)
            changed = reread / "scoring" / (SUITES[0] + "_scoring.jsonl")
            changed.write_text(changed.read_text().replace("synthetic target", "different target"))
            with self.assertRaisesRegex(ValueError, "direct content reread differs"):
                verify_package(reread, package)

    def test_gold_field_and_missing_identity_cannot_silently_pass(self):
        base = {"identity": "suite/1", "benchmark": "suite", "task": "suite", "source_id": 1,
                "source_index": 0, "split": "test", "language": "en", "problem": "Synthetic question",
                "user_message": "Solve it.", "answer_spec": {"kind": "text"}}
        with self.assertRaisesRegex(ValueError, "scoring field in inference"):
            validate_pair([{**base, "solution": "not permitted"}], [{"identity": "suite/1"}])
        with self.assertRaisesRegex(ValueError, "scoring membership/order differs"):
            validate_pair([base], [{"identity": "suite/2"}])


if __name__ == "__main__":
    unittest.main()
