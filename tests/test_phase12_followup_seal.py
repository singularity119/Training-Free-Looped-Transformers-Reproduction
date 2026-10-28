"""Closed-object recovery and streaming seal compatibility, with artificial inputs."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from tflt.loopscope import phase12_followup_acquisition as acquisition
from tflt.loopscope import phase12_followup_scoring as scoring


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase12_followup_seal.py"
SPEC = importlib.util.spec_from_file_location("followup_seal_for_tests", SCRIPT)
seal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seal)


def artificial_inputs():
    return [{"identity": "synthetic-autologi/" + str(index), "benchmark": "autologi",
             "task": "synthetic", "user_message": "Return any permitted list.",
             "engineering_synthetic": True} for index in range(2)]


def artificial_schedule(rows):
    # Two native responses suffice to exercise a complete benchmark/cell here;
    # production schedule generation separately verifies the full160370 matrix.
    return [item for item in acquisition.schedule(rows, formal=False) if item["cell_key"] == "native"]


def raw_for(planned):
    return {**planned, "schema": acquisition.RAW_SCHEMA, "status": "OK",
            "cell": acquisition.selected_cells(planned["benchmark"])[planned["cell_key"]],
            "target_gold_loaded": False, "raw_completion": "[1, 2]",
            "generated_text_with_special_tokens": "[1, 2]<|im_end|>",
            "generated_token_ids": [17, 151645], "generated_token_count": 2,
            "input_token_ids": [1, 2, 3], "prompt_token_length": 3, "eos_reached": True}


def make_root(path, prior=()):
    path.mkdir()
    (path / "experiment.json").write_text(json.dumps({"source_commit": "synthetic-source",
        "phase": "formal", "planned_records": 160370, "prior_roots": [str(p) for p in prior]}))
    return path


def commit_raw(root, sequence, record):
    worker = root / "runs/worker-00-slot-00"
    (worker / "records").mkdir(parents=True, exist_ok=True)
    destination = worker / "records" / ("record-%06d.jsonl" % sequence)
    destination.write_text(json.dumps(record) + "\n")
    return worker


class ClosedObjectSealTests(unittest.TestCase):
    def test_closed_records_survive_partial_aggregate_and_zero_record_attempt(self):
        rows = artificial_inputs()
        planned = artificial_schedule(rows)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            empty = make_root(base / "empty-failed-attempt")
            prior = make_root(base / "prior")
            worker = commit_raw(prior, 1, raw_for(planned[0]))
            (worker / "records.jsonl").write_text('{"partial":"open-stream')
            current = make_root(base / "current", [empty, prior])
            with patch.object(seal, "load_inputs", return_value=rows), \
                    patch.object(seal, "schedule", return_value=planned):
                result = seal.run("prepare", "unused-inference-root", current, "synthetic-source")
            self.assertEqual((result["prior_successful"], result["missing"]), (1, 1))
            self.assertEqual(json.loads((current / "selection.json").read_text()), planned[1:])
            self.assertEqual(list(seal.records([empty])), [])

    def test_sqlite_rejects_duplicate_success_across_attempts(self):
        planned = artificial_schedule(artificial_inputs())
        with tempfile.TemporaryDirectory() as directory:
            a = make_root(Path(directory) / "a")
            b = make_root(Path(directory) / "b")
            commit_raw(a, 1, raw_for(planned[0]))
            commit_raw(b, 1, raw_for(planned[0]))
            connection = sqlite3.connect(":memory:")
            connection.execute("CREATE TABLE raw (identity TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            with self.assertRaisesRegex(ValueError, "duplicate complete raw"):
                seal.collect(connection, [a, b], planned)
            connection.close()

    def test_closed_seal_matches_B_blind_record_protocol_without_gold(self):
        rows = artificial_inputs()
        planned = artificial_schedule(rows)
        raw = [raw_for(item) for item in planned]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = make_root(base / "current")
            for sequence, record in enumerate(raw, 1):
                commit_raw(root, sequence, record)
            with patch.object(seal, "load_inputs", return_value=rows), \
                    patch.object(seal, "schedule", return_value=planned):
                result = seal.run("close", "unused-inference-root", root, "synthetic-source")
            manifest = json.loads((root / "sealed/blind_seal.json").read_text())
            self.assertEqual(result["records"], 2)
            self.assertEqual(manifest["schema"], scoring.SCHEMA)
            self.assertTrue(manifest["acquisition_complete"])
            self.assertEqual(manifest["engineering_missing_n"], 0)
            self.assertEqual(manifest["planned_records"], planned)
            self.assertFalse(manifest["target_gold_loaded"])
            actual = [json.loads(line) for line in
                      (root / "sealed/raw_and_extractions.jsonl").read_text().splitlines()]
            scoring.validate_schedule(rows, manifest["planned_records"], False)
            reference = scoring.blind_seal(rows, planned, raw, base / "B-reference", synthetic=True)
            expected = [json.loads(line) for line in
                        (base / "B-reference" / reference["records_file"]).read_text().splitlines()]
            self.assertEqual(actual, expected)
            self.assertTrue(all(item["extraction"]["extraction_status"] == "ok" for item in actual))
            self.assertEqual(result["generated_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
