"""Decision-critical contract checks; no model, gold, or external dependency."""
import copy
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import unittest

from tflt.loopscope import phase12_followup_acquisition as acquisition
from tflt.loopscope.phase12_pipeline import selected_cells as original_cells


def input_row(benchmark, index=0):
    row = {"identity": benchmark + "/" + str(index), "benchmark": benchmark,
           "task": benchmark, "user_message": "A packed prompt, including native examples."}
    if benchmark == "livecodebench":
        row["benchmark"] = "livecodebench_v5"
        row["system_message"] = "Preserve this system instruction."
    if benchmark == "supergpqa":
        row["qwen_alignment"] = {"prepared_shots": 5, "prepared_cot": True}
    return row


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append(copy.deepcopy(messages))
        text = json.dumps(messages) + ("assistant:" if add_generation_prompt else "")
        return self.encode(text, False) if tokenize else text

    def encode(self, text, add_special_tokens):
        return [ord(char) for char in text]


class FakeInputVector:
    def __init__(self, values):
        self.values = values

    def unique(self):
        return sorted(set(self.values))


class FakeInputs:
    def __init__(self, values):
        self.values = values
        self.shape = (len(values), len(values[0]))

    def __getitem__(self, indices):
        row, columns = indices
        return FakeInputVector(self.values[row][columns])


class FakeScoreSlice:
    def __init__(self, parent, row, columns):
        self.parent, self.row, self.columns = parent, row, columns

    def __isub__(self, value):
        for index in self.columns:
            self.parent.values[self.row][index] -= value
        return self


class FakeScores:
    def __init__(self, values):
        self.values = copy.deepcopy(values)

    def __getitem__(self, indices):
        return FakeScoreSlice(self, *indices)

    def __setitem__(self, indices, value):
        # An augmented indexed assignment writes its already updated view back.
        assert isinstance(value, FakeScoreSlice) and value.parent is self


def raw_for(planned):
    return {**planned, "schema": acquisition.RAW_SCHEMA, "status": "OK",
            "cell": acquisition.selected_cells(planned["benchmark"])[planned["cell_key"]],
            "target_gold_loaded": False, "raw_completion": "not an answer",
            "generated_text_with_special_tokens": "not an answer<|im_end|>",
            "generated_token_ids": [17, 151645], "generated_token_count": 2,
            "input_token_ids": [1, 2, 3], "prompt_token_length": 3, "eos_reached": True}


class FollowupContractTests(unittest.TestCase):
    def test_full_frozen_matrix_and_independent_paired_seed(self):
        rows = [input_row(benchmark, index)
                for benchmark in acquisition.BENCHMARKS
                for index in range(acquisition.COUNTS[benchmark])]
        planned = acquisition.schedule(rows)
        self.assertEqual(len(planned), 160370)
        self.assertEqual(Counter(item["cell_key"] for item in planned),
                         {key: 32074 for key in acquisition.CELLS})
        aime = [item for item in planned if item["benchmark"] == "aime2025"]
        self.assertEqual(len(aime), 1920 * 5)
        first = aime[:64]
        self.assertEqual([item["rollout_index"] for item in first], list(range(64)))
        self.assertEqual(len({item["seed"] for item in first}), 64)
        self.assertEqual(first[0]["seed"], 20261026 + 64 * 2458)
        paired = defaultdict(set)
        for item in planned:
            paired[(item["identity"], item["rollout_index"])].add(item["seed"])
            self.assertEqual(item["max_new_tokens"],
                             38912 if item["benchmark"] == "aime2025" else 32768)
        self.assertTrue(all(len(seeds) == 1 for seeds in paired.values()))
        self.assertEqual(len({next(iter(seeds)) for seeds in paired.values()}), 32074)

    def test_native_roles_and_packed_examples_are_preserved_once(self):
        tokenizer = FakeTokenizer()
        lcb = input_row("livecodebench")
        acquisition.prepare_row(lcb, tokenizer)
        self.assertEqual(tokenizer.calls[0], [
            {"role": "system", "content": lcb["system_message"]},
            {"role": "user", "content": lcb["user_message"]}])
        tokenizer.calls.clear()
        super_row = input_row("supergpqa")
        acquisition.prepare_row(super_row, tokenizer)
        self.assertEqual(tokenizer.calls[0], [{"role": "user", "content": super_row["user_message"]}])

    def test_inference_file_whitelist_and_overlay_requirement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for benchmark in acquisition.BENCHMARKS:
                (root / (benchmark + ".jsonl")).write_text(json.dumps(input_row(benchmark)) + "\n")
            (root / "scoring.jsonl").write_text("not JSON and never opened")
            rows = acquisition.load_inputs(root, formal=False)
            self.assertEqual(len(rows), 5)
            self.assertEqual([row["canonical_index"] for row in rows], list(range(5)))
            bad = [input_row("supergpqa")]
            del bad[0]["qwen_alignment"]
            with self.assertRaisesRegex(ValueError, "five-shot CoT"):
                acquisition.validate_inputs(bad)

    def test_input_barrier_and_context_bound(self):
        for field in ("gold", "solution", "private_test_cases", "constraint_list"):
            row = input_row("autologi")
            row[field] = "forbidden"
            with self.assertRaisesRegex(ValueError, "scoring fields"):
                acquisition.validate_inputs([row], formal=False)
        row = input_row("autologi")
        row["user_message"] = "x" * acquisition.MAX_LENGTH
        with self.assertRaisesRegex(ValueError, "context"):
            acquisition.prepare_row(row, FakeTokenizer())

    def test_numerical_recipes_match_passed_C(self):
        new = acquisition.selected_cells("aime2025")
        for key, old in original_cells().items():
            allowed = {"cell_id", "max_new_tokens", "sampling", "acquisition_contract"}
            self.assertEqual({k: v for k, v in new[key].items() if k not in allowed},
                             {k: v for k, v in old.items() if k not in allowed})
            self.assertEqual(new[key]["max_new_tokens"], 38912)
            self.assertEqual(new[key]["sampling"]["repetition_penalty"], 1.0)

    def test_rank_slot_partition_and_missing_only_stability(self):
        planned = acquisition.schedule([input_row("aime2025")], formal=False)
        all_work = [acquisition.assigned_work(planned, 8, rank, 2, slot)
                    for rank in range(8) for slot in range(2)]
        self.assertEqual(sum(map(len, all_work)), len(planned))
        self.assertEqual({acquisition.key(item) for part in all_work for item in part},
                         {acquisition.key(item) for item in planned})
        selection = planned[::7]
        for rank in range(8):
            for slot in range(2):
                filtered = acquisition.assigned_work(planned, 8, rank, 2, slot, selection)
                normal = acquisition.assigned_work(planned, 8, rank, 2, slot)
                wanted = {acquisition.key(item) for item in selection}
                self.assertEqual(filtered, [item for item in normal if acquisition.key(item) in wanted])
        with self.assertRaisesRegex(ValueError, "selection"):
            acquisition.assigned_work(planned, 8, 0, selection=[planned[0], planned[0]])

    def test_generated_only_unique_additive_presence(self):
        processor = acquisition.GeneratedOnlyPresencePenalty(prompt_length=3)
        scores = FakeScores([[0.5] * 10, [-1.0] * 10])
        result = processor(FakeInputs([[7, 8, 9, 2, 2, 3], [7, 8, 9, 4, 4, 4]]), scores)
        self.assertIs(result, scores)
        self.assertEqual(scores.values[0][2], -1.0)  # Once, not frequency x2.
        self.assertEqual(scores.values[0][3], -1.0)
        self.assertEqual(scores.values[0][7], 0.5)   # Prompt-only token unchanged.
        self.assertEqual(scores.values[1][4], -2.5)  # Additive also for negative logits.
        self.assertEqual(scores.values[1][2], -1.0)  # Independent batch state.
        fresh = FakeScores([[0.5] * 10])
        processor(FakeInputs([[7, 8, 9]]), fresh)
        self.assertEqual(fresh.values, [[0.5] * 10])
        with self.assertRaisesRegex(ValueError, "1.5"):
            acquisition.GeneratedOnlyPresencePenalty(3, penalty=1.0)

    def test_recovery_keeps_bad_model_text_but_rejects_broken_engineering(self):
        planned = acquisition.schedule([input_row("autologi")], formal=False)
        complete = raw_for(planned[0])
        failed = {**planned[1], "status": "ENGINEERING_FAILURE", "raw_completion": None}
        successful, missing = acquisition.recover_successful([complete, failed], planned)
        self.assertEqual(len(successful), 1)
        self.assertEqual(missing, planned[1:])
        # No answer parser decides reuse; arbitrary malformed model text still persists.
        self.assertEqual(acquisition.validate_raw(complete, planned[0]), acquisition.key(planned[0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            acquisition.recover_successful([complete, complete], planned)
        for mutate in (
            {"seed": complete["seed"] + 1}, {"target_gold_loaded": True},
            {"generated_token_count": 3}, {"extraction": {}},
            {"generated_token_ids": [17, 18], "eos_reached": False}):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                acquisition.validate_raw({**complete, **mutate}, planned[0])


if __name__ == "__main__":
    unittest.main()
