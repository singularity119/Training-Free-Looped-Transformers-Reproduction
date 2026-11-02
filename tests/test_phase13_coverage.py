import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from tflt.loopscope.phase11_accuracy import termination
from tflt.loopscope.phase13_runner import EOS_IDS, extract, load_panel

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("coverage13", ROOT / "scripts/loopscope/phase13_coverage.py")
coverage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coverage)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.panel = load_panel(ROOT / ".planning/phase13/gate_a/panel.jsonl")

    def record(self, arm="Native", text="Final answer: (A)"):
        item = self.panel[0]
        multiplier = 1 if arm == "Native" else 3
        record = {**item, "schema": "loopscope.phase13.raw.v1", "status": "OK", "cell_key": arm,
            "target_gold_loaded": False, "benchmark": "gpqa_main", "task": "gpqa_main",
            "input_token_ids": [1, 2], "prompt_token_length": 2,
            "generated_token_ids": [10, EOS_IDS[0]], "raw_completion": text,
            "elapsed_seconds": 1.5, "peak_allocated_bytes": 100, "peak_reserved_bytes": 120,
            "runtime_evidence": {"prefill_count": 1, "decode_count": 1, "cache_growth_closed": True,
                "last_cache_length": 3, "calls_per_forward_per_layer": multiplier,
                "original_layer_calls": {str(i): {"prefill": multiplier, "decode": multiplier}
                                         for i in range(15, 19)}},
            "diagnostics": {"status": "NOT_APPLICABLE_NATIVE_NO_LOOP"},
            **termination([10, EOS_IDS[0]], EOS_IDS, 8192)}
        record["extraction"] = extract(record, text)
        if arm != "Native":
            detail = {"spectrum_before": [2, 1], "spectrum_after_actual_row_cast": [1, 1],
                      "top1_abs_cos": None, "head_principal_angles_radians": None}
            record["diagnostics"] = {"arm": arm, "identity": item["identity"], "fit_count": 2,
                "decode_refits": 0, "bank_released": True, "forward_counts": {"prefill": 1, "decode": 1},
                "prefill": [{"t": t, "s1": 2, "s2": 1, "gap": 1, "top1_energy_fraction": .8,
                    "projection_energy": 1, "update_norm": 1, "norm_before": 2, "norm_after": 1,
                    "detail": detail} for t in (0, 1)],
                "cross_step_t0_t1": {"comparison": "own_unmodified_prefill_residuals",
                    "top1_abs_cos": None, "head_principal_angles_radians": None,
                    "t0_active_rank_gamma1": 1, "t1_active_rank_gamma1": 1}}
        return record

    def write(self, root, record, name):
        path = root / "worker-0/records" / (name + ".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record) + "\n")

    def test_partial_retry_parse_failure_and_invalid_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, self.record(text="no explicit final"), "one")
            bad = self.record("B")
            del bad["diagnostics"]["cross_step_t0_t1"]
            self.write(root, bad, "bad")
            summary, missing, invalid = coverage.inventory(self.panel, [root])
            self.assertEqual((summary["valid_pairs"], summary["parse_failures"], summary["invalid_records"]), (1, 1, 1))
            self.assertFalse(summary["complete"])
            self.assertEqual(len(missing), 3839)
            self.assertEqual(summary["successful_record_seconds"], 1.5)
            self.write(root / "retry", self.record("B"), "fixed")
            summary, missing, invalid = coverage.inventory(self.panel, [root])
            self.assertEqual(summary["valid_pairs"], 2)
            self.assertEqual(len(invalid), 1)

    def test_expected_subset_and_duplicate_success(self):
        record = self.record("B")
        expected = [{k: record[k] for k in ("panel_index", "identity", "cell_key")}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, record, "one")
            summary, missing, invalid = coverage.inventory(self.panel, [root], expected)
            self.assertTrue(summary["complete"])
            self.assertEqual((missing, invalid), ([], []))
            self.write(root / "retry", record, "duplicate")
            with self.assertRaisesRegex(ValueError, "duplicate successful pair"):
                coverage.inventory(self.panel, [root], expected)

    def test_extraction_budget_and_runtime_drift_rejected(self):
        good = self.record()
        bad_records = []
        for key, value in (("identity", "wrong"), ("max_new_tokens", 100),
                           ("extraction", {}), ("target_gold_loaded", True)):
            bad_records.append({**good, key: value})
        bad = copy.deepcopy(good)
        bad["runtime_evidence"]["cache_growth_closed"] = False
        bad_records.append(bad)
        for record in bad_records:
            with self.assertRaises(ValueError):
                coverage.validate_record(record, {p["panel_index"]: p for p in self.panel})


if __name__ == "__main__":
    unittest.main()
