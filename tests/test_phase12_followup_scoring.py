"""Synthetic-only integration; never execute a candidate or private pickle here."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tflt.loopscope.phase12_followup_scoring import blind_seal, jsonl, score_seal, validate_schedule
from tflt.loopscope.phase12_followup_scoring_sandbox import DockerSandbox


class FollowupScoringIntegration(unittest.TestCase):
    def inputs(self):
        return [
            {"identity": "synthetic/aime", "benchmark": "aime2025", "engineering_synthetic": True},
            {"identity": "synthetic/super", "benchmark": "supergpqa", "engineering_synthetic": True,
             "options": ["red", "green", "blue", "black"], "answer_spec": {"legal_labels": list("ABCD")}},
            {"identity": "synthetic/zebra", "benchmark": "zebralogic", "engineering_synthetic": True,
             "answer_spec": {"kind": "zebra_grid", "columns": ["Name"], "houses": 2}},
        ]

    def test_separate_seal_gold_join_and_super_two_decisions(self):
        rows = self.inputs()
        expected = [{"identity": row["identity"], "cell_id": "synthetic-cell", "rollout_id": row["identity"] + "/only"}
                    for row in rows]
        raw = [dict(expected[0], raw_completion=r"Final Answer: \boxed{007}"),
               dict(expected[1], raw_completion="Answer: b"),
               dict(expected[2], raw_completion=json.dumps({"solution": {
                   "House 2": {"Name": [" bob ", "ignored"]}, "House 1": {"Name": "ADA"}}}))]
        targets = [{"identity": rows[0]["identity"], "canonical_answer": "7"},
                   {"identity": rows[1]["identity"], "answer_letter": "B"},
                   {"identity": rows[2]["identity"], "target": {"header": ["House", "Name"],
                       "rows": [["1", "Ada"], ["2", "Bob"]]}}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seal = blind_seal(rows, expected, raw, root / "blind", synthetic=True)
            self.assertFalse(seal["target_gold_loaded"])
            records = list(jsonl(root / "blind/raw_and_extractions.jsonl"))
            self.assertEqual(records[1]["raw_record"], raw[1])
            self.assertEqual(records[1]["extraction"]["primary"]["value"], "B")
            self.assertEqual(records[1]["extraction"]["author_control"]["value"], "b")
            summary = score_seal(rows, None, root / "blind/blind_seal.json", root / "scored",
                                 DockerSandbox(root), synthetic_targets=targets)
            self.assertTrue(summary["complete"])
            self.assertTrue(all(record["target_gold_loaded"] and record["extraction_was_blind"]
                                for record in jsonl(root / "scored/scored.jsonl")))
            self.assertEqual([group["accuracy_percent"] for group in summary["groups"]], [100, 100, 100])
            super_group = next(group for group in summary["groups"] if group["benchmark"] == "supergpqa")
            self.assertEqual(super_group["author_control_accuracy_percent"], 0)
            zebra_group = next(group for group in summary["groups"] if group["benchmark"] == "zebralogic")
            self.assertEqual(zebra_group["auxiliary_cell_accuracy"], 1)

    def test_missing_work_is_recorded_without_complete_accuracy(self):
        row = self.inputs()[0]
        expected = [{"identity": row["identity"], "cell_id": "synthetic-cell", "rollout_id": str(index)} for index in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = blind_seal([row], expected, [dict(expected[0], raw_completion="Answer: 8")], root / "blind", synthetic=True)
            self.assertEqual(manifest["engineering_missing_n"], 1)
            summary = score_seal([row], None, root / "blind/blind_seal.json", root / "scored", DockerSandbox(root),
                                 synthetic_targets=[{"identity": row["identity"], "canonical_answer": "7"}])
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["groups"][0]["planned_n"], 2)
            self.assertIsNone(summary["groups"][0]["accuracy_percent"])
            self.assertEqual(summary["groups"][0]["correct_n"], 0)

    def test_aime_formal_schedule_requires1920_not_vote(self):
        rows = [{"identity": "artificial-aime/" + str(i), "benchmark": "aime2025"} for i in range(30)]
        schedule = [{"identity": row["identity"], "cell_id": "declared-future-cell", "rollout_index": index,
                     "rollout_id": f"{row['identity']}/rollout-{index:03d}"} for row in rows for index in range(64)]
        self.assertEqual(len(schedule), 1920)
        validate_schedule(rows, schedule, synthetic=False)
        with self.assertRaisesRegex(ValueError, "30\*64"):
            validate_schedule(rows, schedule[:-1], synthetic=False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_schedule(rows, schedule + schedule[:1], synthetic=False)

    def test_no_container_is_environment_error_and_never_native_fallback(self):
        with patch("tflt.loopscope.phase12_followup_scoring_sandbox.shutil.which", return_value=None), \
             patch("tflt.loopscope.phase12_followup_scoring_sandbox.subprocess.run") as run:
            result = DockerSandbox("/unused").autologi({"candidate": "[1]", "scoring_row": {}})
        self.assertIsNone(result["correct"])
        self.assertFalse(result["execution_complete"])
        self.assertEqual(result["score_status"], "environment_unavailable")
        run.assert_not_called()

    def test_environment_failure_preserves_lcb_identity_and_denominator(self):
        row = {"identity": "synthetic/lcb", "benchmark": "livecodebench_v5", "engineering_synthetic": True}
        expected = [{"identity": row["identity"], "cell_id": "own-cell", "rollout_id": "explicit-rollout"}]
        target = {"identity": row["identity"], "public_test_cases": [], "metadata": {},
                  "private_test_cases": "NOT_DECODED_ON_HOST"}
        with tempfile.TemporaryDirectory() as directory, \
             patch("tflt.loopscope.phase12_followup_scoring_sandbox.shutil.which", return_value=None):
            root = Path(directory)
            blind_seal([row], expected, [dict(expected[0], raw_completion="```python\nprint(2)\n```")],
                       root / "blind", synthetic=True)
            summary = score_seal([row], None, root / "blind/blind_seal.json", root / "scored", DockerSandbox(root),
                                 synthetic_targets=[target])
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["groups"][0]["planned_n"], 1)
            self.assertEqual(summary["groups"][0]["environment_or_missing_n"], 1)
            self.assertIsNone(summary["groups"][0]["accuracy_percent"])

    def test_cli_two_step_synthetic_processes(self):
        script = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase12_followup_score.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self.inputs()[0]
            planned = {"identity": row["identity"], "cell_id": "synthetic-cell", "rollout_id": "own-0"}
            for name, values in (("inputs.jsonl", [row]), ("raw.jsonl", [dict(planned, raw_completion="Answer: 7")]),
                                 ("targets.jsonl", [{"identity": row["identity"], "canonical_answer": "007"}])):
                (root / name).write_text("".join(json.dumps(value) + "\n" for value in values))
            (root / "schedule.json").write_text(json.dumps([planned]))
            for command in (["extract", "--schedule", str(root / "schedule.json"), "--raw", str(root / "raw.jsonl"),
                             "--output-dir", str(root / "blind")],
                            ["score", "--seal", str(root / "blind/blind_seal.json"), "--synthetic-targets",
                             str(root / "targets.jsonl"), "--output-dir", str(root / "scored")]):
                subprocess.run([sys.executable, str(script), *command, "--synthetic-inputs", str(root / "inputs.jsonl")],
                               check=True, capture_output=True, text=True)
            self.assertTrue(json.loads((root / "scored/summary.json").read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
