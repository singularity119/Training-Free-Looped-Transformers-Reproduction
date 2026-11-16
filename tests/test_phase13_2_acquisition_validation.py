import json
from pathlib import Path
import tempfile
import unittest

from tflt.loopscope.phase13_2.acquisition_validation import (
    load_valid_records, stable_shards, summarize_coverage, validate_record,
)


def row(identity="a", stratum="s"):
    return dict(identity=identity, benchmark="mmlu_pro", stratum=stratum,
                target_gold_loaded=False, options=["one", "two"])


def record(identity="a", policy="native", stratum="s", missing=False):
    probe = dict(entropy=[1.0] * 33, kl_to_final=[0.1] * 32 + [0.0],
                 projection_max_abs=0.0, prediction_position=1)
    return dict(schema_version=1, kernel_policy=policy, identity=identity,
                benchmark="mmlu_pro", stratum=stratum, input_ids=[1, 2],
                generated_ids=[3, 4, 248046], generated_text="Final answer: A",
                stop_reason="eos", terminal_token_id=248046, truncated=False,
                answer_anchor=dict(status="no_final_commitment" if missing else "ok",
                                   token_index=None if missing else 1,
                                   character_start=None if missing else 14,
                                   value=None if missing else "A", merged_marker=False),
                p0=probe, panswer=None if missing else dict(probe, prediction_position=2),
                resources={}, provenance={})


class AcquisitionValidationTests(unittest.TestCase):
    def test_resume_keeps_eager_and_sdpa_separate(self):
        eager = record()
        eager["provenance"] = {"runtime": {"attention": "eager"}}
        validate_record(eager, row(), "native", "eager")
        with self.assertRaisesRegex(ValueError, "backend differs"):
            validate_record(eager, row(), "native", "sdpa")
        sdpa = record()
        sdpa["attention_backend"] = "sdpa"
        validate_record(sdpa, row(), "native", "sdpa")

    def test_stable_shards_and_resume(self):
        rows = [row(x) for x in "dcba"]
        self.assertEqual([[r["identity"] for r in s] for s in stable_shards(rows, 3)],
                         [["a", "d"], ["b"], ["c"]])
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("first", "same"):
                p = Path(tmp) / (name + ".json")
                p.write_text(json.dumps(record()))
                paths.append(p)
            loaded = load_valid_records(paths, rows, "native")
            self.assertEqual(set(loaded), {"a"})
            changed = record()
            changed["generated_ids"][0] = 7
            paths[-1].write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
                load_valid_records(paths, rows, "native")

    def test_position_and_finite_readback(self):
        self.assertIsInstance(validate_record(record(), row(), "native"), dict)
        for field, value in (("prediction_position", 1), ("entropy", [float("nan")] * 33)):
            changed = record()
            changed["panswer"][field] = value
            with self.assertRaises(ValueError):
                validate_record(changed, row(), "native")
        changed = record()
        changed["identity"] = "wrong"
        with self.assertRaisesRegex(ValueError, "membership"):
            validate_record(changed, row(), "native")

    def test_all_frozen_answer_schema_forms(self):
        expected = row()
        del expected["options"]
        expected["choice_labels"] = ["A", "B", "C", "D"]
        validate_record(record(), expected, "native")
        del expected["choice_labels"]
        expected["answer_spec"] = {"kind": "native_choice", "options": [{"label": "A", "text": "one"}]}
        validate_record(record(), expected, "native")
        expected["answer_spec"] = {"kind": "literal", "values": ["True", "False"]}
        changed = record()
        changed["answer_anchor"]["value"] = "True"
        validate_record(changed, expected, "native")

    def test_truncation_is_scientific_missing_not_invalid(self):
        changed = record(missing=True)
        changed.update(generated_ids=[3] * 8192, stop_reason="max_new_tokens",
                       terminal_token_id=None, truncated=True)
        changed["answer_anchor"]["status"] = "truncated"
        validate_record(changed, row(), "native")
        changed["generated_ids"].pop()
        with self.assertRaisesRegex(ValueError, "budget stop"):
            validate_record(changed, row(), "native")

    def test_coverage_preserves_missing_strata_and_joint_set(self):
        rows = [row("a", "s"), row("b", "empty_answer")]
        native = {"a": record(), "b": record("b", stratum="empty_answer", missing=True)}
        fused = {"a": record(policy="fused", missing=True)}
        summary = summarize_coverage({"native": native, "fused": fused}, rows)
        self.assertFalse(summary["complete_both_routes"])
        self.assertEqual(summary["cross_route_common_p0"], ["a"])
        self.assertEqual(summary["all_routes_and_positions_common"], [])
        self.assertEqual(summary["routes"]["native"]["by_stratum"]["mmlu_pro"]["empty_answer"]["panswer"], 0)
        self.assertEqual(summary["routes"]["fused"]["missing_acquisition"], 1)


if __name__ == "__main__":
    unittest.main()
