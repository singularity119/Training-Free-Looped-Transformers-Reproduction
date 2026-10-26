import json
import tempfile
import unittest
from pathlib import Path

from tflt.loopscope.phase12_pipeline import (
    BENCHMARKS, CELLS, COUNTS, actual_seed, assignments, merge_and_seal,
    prepare_row, selected_cells, shard_summary, synthetic_inputs, validate_phase_seal, close_phase, load_inputs,
)


class TokenizerStub:
    chat_template = "single user artificial test template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt and len(messages) == 1 and messages[0]["role"] == "user"
        text = "<user>" + messages[0]["content"] + "<assistant>"
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


class Phase12PipelineTests(unittest.TestCase):
    def test_cells_have_real_plain_loop_and_frozen_online_configs(self):
        cells = selected_cells()
        self.assertEqual(tuple(cells), CELLS)
        for key in ("native", "loop_k2", "loop_k3"):
            self.assertIsNone(cells[key]["intervention_mode"])
            self.assertIsNone(cells[key]["direction_policy"])
            self.assertEqual(cells[key]["damping_scope"], "none")
        self.assertEqual((cells["current_t_k2_l05"]["k"], cells["current_t_k2_l05"]["direction_policy"],
                          cells["current_t_k2_l05"]["strength"]), (2, "current_t", .5))
        self.assertEqual((cells["fixed_t0_k3_l09"]["k"], cells["fixed_t0_k3_l09"]["direction_policy"],
                          cells["fixed_t0_k3_l09"]["strength"]), (3, "fixed_t0", .9))

    def test_complete_42915_assignment_16_ranks(self):
        rows = [{"identity": f"{benchmark}/{index}", "benchmark": benchmark}
                for benchmark in BENCHMARKS for index in range(COUNTS[benchmark])]
        result = assignments(rows, 16)
        self.assertEqual(len(result), 42915)
        pairs = {(r["identity"], r["cell_key"]) for r in result}
        self.assertEqual(len(pairs), 42915)
        sets = [{(r["identity"], r["cell_key"]) for r in result if r["rank"] == rank} for rank in range(16)]
        self.assertEqual(set.union(*sets), pairs)
        for rank, own in enumerate(sets):
            self.assertTrue(all(not own.intersection(other) for other in sets[rank+1:]))
        self.assertEqual(shard_summary(rows)["rank_counts"],
                         {str(rank): 2683 if rank < 3 else 2682 for rank in range(16)})
        self.assertEqual({r["seed"] for r in result[:5]}, {actual_seed(0)})

    def test_single_user_projection_no_truncation(self):
        row = synthetic_inputs()[0]
        prepared = prepare_row(row, TokenizerStub())
        self.assertEqual(prepared["prompt_token_length"], len(prepared["input_ids"]))
        self.assertEqual(prepared["user_message"], row["user_message"])
        self.assertEqual(len(synthetic_inputs(long=True)), 10)
        self.assertEqual([r["canonical_index"] for r in synthetic_inputs(long=True)], list(range(10)))
        self.assertEqual([r["benchmark"] for r in synthetic_inputs(long=True)],
                         ["logiqa2", "math500", "math500"] + ["bbh"] * 7)
        self.assertTrue(all(r["engineering_synthetic"] for r in synthetic_inputs()))

    def test_raw_and_extraction_closure_before_scoring(self):
        inputs = synthetic_inputs()
        records = [{"identity": row["identity"], "cell_key": cell, "raw_completion": "Answer: (A)",
                    "extraction": {"extraction_status": "ok", "kind": "option", "value": "A"}}
                   for row in inputs for cell in CELLS]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.jsonl"
            raw.write_text("".join(json.dumps(row) + "\n" for row in records[:-1]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                merge_and_seal(inputs, [raw], root / "incomplete", formal=False)
            raw.write_text("".join(json.dumps(row) + "\n" for row in records))
            phase = merge_and_seal(inputs, [raw], root / "sealed", formal=False)
            self.assertTrue(phase["all_benchmarks_sealed"])
            self.assertEqual(phase["configuration_samples"], 45)
            self.assertEqual(validate_phase_seal(root / "sealed/phase_seal.json", allow_synthetic=True), phase)
            with self.assertRaisesRegex(ValueError, "synthetic seal"):
                validate_phase_seal(root / "sealed/phase_seal.json")

    def test_incremental_benchmark_seals_then_full_closure(self):
        inputs = synthetic_inputs(long=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for benchmark in BENCHMARKS:
                rows = [row for row in inputs if row["benchmark"] == benchmark]
                (root / (benchmark + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))
                records = [{"identity": row["identity"], "cell_key": cell, "raw_completion": None,
                            "extraction": {"extraction_status": "engineering_failure"}}
                           for row in rows for cell in CELLS]
                raw = root / (benchmark + "_raw.jsonl")
                raw.write_text("".join(json.dumps(record) + "\n" for record in records))
                merge_and_seal(inputs, [raw], root / benchmark, formal=False, benchmark=benchmark)
                paths.append(root / benchmark / (benchmark + "_seal.json"))
            self.assertEqual(load_inputs(root, formal=False), inputs)
            phase = close_phase(paths, root / "phase_seal.json", formal=False)
            self.assertEqual(phase["configuration_samples"], 50)
            self.assertEqual(validate_phase_seal(root / "phase_seal.json", allow_synthetic=True), phase)


if __name__ == "__main__":
    unittest.main()
