"""Reduced main recovery retains all old closed raw and indexes excluded extras."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from tflt.loopscope import phase12_followup_acquisition as acquisition
from tflt.loopscope import phase12_followup_population as population
from tflt.loopscope import phase12_followup_scoring as scoring

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase12_followup_seal.py"
SPEC = importlib.util.spec_from_file_location("followup_subset_seal_for_tests", SCRIPT)
seal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seal)
RECIPES = {benchmark: acquisition.selected_cells(benchmark) for benchmark in acquisition.BENCHMARKS}


def artificial_full_inputs():
    rows = []
    for benchmark in acquisition.BENCHMARKS:
        for index in range(acquisition.COUNTS[benchmark]):
            row = {"identity": "synthetic/" + benchmark + "/" + str(index),
                "benchmark": "livecodebench_v5" if benchmark == "livecodebench" else benchmark,
                "task": "synthetic-only", "user_message": "Artificial input, no labels.",
                "canonical_index": len(rows)}
            if benchmark == "livecodebench":
                row["system_message"] = "Artificial system instruction."
            if benchmark == "supergpqa":
                row["qwen_alignment"] = {"prepared_shots": 5, "prepared_cot": True}
            rows.append(row)
    return rows


def raw_for(planned):
    return {**planned, "schema": acquisition.RAW_SCHEMA, "status": "OK",
        "cell": RECIPES[planned["benchmark"]][planned["cell_key"]], "target_gold_loaded": False,
        "raw_completion": "Artificial unparsed answer.",
        "generated_text_with_special_tokens": "Artificial unparsed answer.<|im_end|>",
        "generated_token_ids": [17, 151645], "generated_token_count": 2,
        "input_token_ids": [1, 2, 3], "prompt_token_length": 3, "eos_reached": True}


def make_root(path, *, plan=None, prior=()):
    path.mkdir()
    config = {"source_commit": "synthetic-source", "phase": "formal",
              "planned_records": 160370 if plan is None else plan["expected_n"],
              "prior_roots": [str(root) for root in prior]}
    if plan is not None:
        config["population_plan"] = plan
    (path / "experiment.json").write_text(json.dumps(config))
    return path


def commit_raw(root, sequence, raw):
    path = root / "runs/worker-00-slot-00/records" / ("record-%06d.jsonl" % sequence)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw) + "\n")
    return path


class PopulationSealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = artificial_full_inputs()
        cls.plan = population.build_plan(cls.rows)
        cls.expected = population.schedule_for_plan(cls.rows, cls.plan)
        cls.universe = acquisition.schedule(cls.rows)
        selected_keys = {acquisition.key(item) for item in cls.expected}
        cls.extra = next(item for item in cls.universe if acquisition.key(item) not in selected_keys)
        cls.extra_aime = next(item for item in cls.universe
                              if item["benchmark"] == "aime2025" and item["rollout_index"] == 8)

    def test_prepare_reuses_selected_old_raw_and_retains_all_extra_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            failed = make_root(base / "zero-record-failed")
            (failed / "failure.json").write_text('{"status":"ENGINEERING_FAILED"}')
            prior = make_root(base / "partially-completed-prior")
            selected_path = commit_raw(prior, 1, raw_for(self.expected[0]))
            extra_paths = [commit_raw(prior, 2, raw_for(self.extra)),
                           commit_raw(prior, 3, raw_for(self.extra_aime))]
            aggregate = selected_path.parents[1] / "records.jsonl"
            aggregate.write_text('{"partial":')
            current = make_root(base / "resume", plan=self.plan, prior=[failed, prior])
            with patch.object(seal, "load_inputs", return_value=self.rows):
                result = seal.run("prepare", "unused-inference", current, "synthetic-source")
            self.assertEqual((result["prior_successful"], result["missing"]), (1, 17034))
            self.assertEqual((result["total_prior_valid_n"], result["retained_extra_n"]), (3, 2))
            self.assertTrue(result["prior_closed_object_rescan_stable"])
            self.assertEqual(result["prior_closed_object_paths_n"], 3)
            selection = json.loads((current / "selection.json").read_text())
            self.assertEqual(selection, self.expected[1:])
            extras = [json.loads(line) for line in
                      Path(result["retained_extras_index"]).read_text().splitlines()]
            self.assertEqual({item["source_path"] for item in extras}, set(map(str, extra_paths)))
            self.assertTrue(all(item["raw_retained_in_place"] and not item["included_in_main_matrix"]
                                for item in extras))
            self.assertTrue(selected_path.exists())
            self.assertTrue(all(path.exists() for path in extra_paths))
            self.assertEqual(aggregate.read_text(), '{"partial":')
            self.assertTrue((failed / "failure.json").exists())

    def test_duplicate_extra_is_rejected_even_though_it_is_not_in_main(self):
        with tempfile.TemporaryDirectory() as directory:
            first = make_root(Path(directory) / "first")
            second = make_root(Path(directory) / "second")
            commit_raw(first, 1, raw_for(self.extra))
            commit_raw(second, 1, raw_for(self.extra))
            connection = sqlite3.connect(":memory:")
            connection.execute("CREATE TABLE raw (identity TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            extras = []
            with self.assertRaisesRegex(ValueError, "duplicate complete raw"):
                seal.collect(connection, [first, second], self.expected,
                             universe_expected=self.universe, extras=extras)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM raw").fetchone()[0], 0)
            self.assertEqual(len(extras), 1)
            connection.close()

    def test_prepare_refuses_new_closed_objects_before_writing_missing_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            prior = make_root(base / "still-changing-prior")
            commit_raw(prior, 1, raw_for(self.expected[0]))
            current = make_root(base / "not-admitted-resume", plan=self.plan, prior=[prior])
            original_collect = seal.collect
            def advancing_collect(*args, **kwargs):
                count = original_collect(*args, **kwargs)
                commit_raw(prior, 2, raw_for(self.expected[1]))
                return count
            with patch.object(seal, "load_inputs", return_value=self.rows), \
                    patch.object(seal, "collect", side_effect=advancing_collect), \
                    self.assertRaisesRegex(ValueError, "paths changed"):
                seal.run("prepare", "unused-inference", current, "synthetic-source")
            self.assertFalse((current / "selection.json").exists())
            self.assertFalse((current / "recovery_ready.json").exists())
            self.assertFalse((current / "schedule.json").exists())
            self.assertTrue((prior / "runs/worker-00-slot-00/records/record-000002.jsonl").exists())

    def test_all17035_closed_main_records_use_distinct_subset_seal(self):
        # Raw producer is replaced by artificial in-memory records here; actual
        # SQLite collection, raw validation, streaming seal and reread all run.
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            prior = make_root(base / "old-full-plan")
            reused = commit_raw(prior, 1, raw_for(self.expected[0]))
            extra_path = commit_raw(prior, 2, raw_for(self.extra_aime))
            root = make_root(base / "reduced-complete", plan=self.plan, prior=[prior])
            original_records = seal.records
            def generated_records(roots, *, with_source=False):
                for current_root in roots:
                    if Path(current_root) == prior:
                        yield from original_records([current_root], with_source=with_source)
                    else:
                        for sequence, item in enumerate(self.expected[1:], 1):
                            raw = raw_for(item)
                            path = str(root / "runs/worker-00-slot-00/records" /
                                       ("record-%06d.jsonl" % sequence))
                            yield (raw, path) if with_source else raw
            with patch.object(seal, "load_inputs", return_value=self.rows), \
                    patch.object(seal, "records", side_effect=generated_records), \
                    patch.object(seal, "validate_schedule", side_effect=AssertionError("old64 validator called")), \
                    patch.object(seal, "extract_one", return_value={"extraction_status": "synthetic_unparsed"}), \
                    redirect_stdout(io.StringIO()):
                result = seal.run("close", "unused-inference", root, "synthetic-source")
            manifest = json.loads((root / "sealed/blind_seal.json").read_text())
            self.assertEqual(result["records"], 17035)
            self.assertEqual(manifest["schema"], "loopscope.phase12.followup.subset.scoring.v1")
            self.assertNotEqual(manifest["schema"], scoring.SCHEMA)
            self.assertEqual(manifest["population_plan"], self.plan)
            self.assertEqual(manifest["aime_records_per_cell"], 240)
            self.assertEqual(manifest["aime_rollouts_per_question"], 8)
            self.assertTrue(manifest["acquisition_complete"])
            self.assertEqual(manifest["retained_extra_n"], 1)
            self.assertEqual(manifest["total_prior_valid_n"], 2)
            self.assertTrue(Path(manifest["retained_extras_index"]).is_file())
            self.assertTrue(reused.exists() and extra_path.exists())
            with (root / "sealed/raw_and_extractions.jsonl").open() as stream:
                first = json.loads(next(stream))
            self.assertEqual(first["raw_record"], raw_for(self.expected[0]))
            self.assertEqual(first["canonical_index"], self.expected[0]["canonical_index"])
            self.assertFalse(manifest["target_gold_loaded"])


if __name__ == "__main__":
    unittest.main()
