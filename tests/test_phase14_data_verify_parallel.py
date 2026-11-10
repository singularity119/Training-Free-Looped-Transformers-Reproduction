"""Tiny synthetic serial/process verifier equivalence; no remote data or model."""

from contextlib import contextmanager
import copy
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts/loopscope")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import phase14_data_verify as verifier


@contextmanager
def tiny_tokenizer_module():
    # Generated fixture is importable in spawned processes as well as the parent.
    with tempfile.TemporaryDirectory(prefix="phase14-verify-test-") as directory:
        Path(directory, "transformers.py").write_text(
            "class Tokenizer:\n"
            "    eos_token_id = 7\n"
            "    def __len__(self): return 8\n"
            "class AutoTokenizer:\n"
            "    @staticmethod\n"
            "    def from_pretrained(*args, **kwargs): return Tokenizer()\n")
        previous = sys.modules.pop("transformers", None)
        sys.path.insert(0, directory)
        try:
            yield directory
        finally:
            sys.path.remove(directory)
            sys.modules.pop("transformers", None)
            if previous is not None:
                sys.modules["transformers"] = previous


def synthetic_rows(count=7):
    return [dict(id=f"synthetic:{i}", row_number=i, subject="physics", source="synthetic",
                 question=f" Synthetic  question {i}? ", answer="Synthetic explanation",
                 reference_answer="Synthetic result", input_ids=[1, 2, 3, 7, 4],
                 labels=[-100, -100, 3, 7, -100], attention_mask=[1] * 5,
                 prompt_tokens=2, supervised_end=4, supervised_tokens=2, total_tokens=5)
            for i in range(count)]


def collect(rows, root, workers):
    batches = (rows[index:index + 2] for index in range(0, len(rows), 2))
    return [item for batch in verifier.validated_batches(
        batches, root, ["Complete unrelated GPQA synthetic question?"], workers)
        for item in batch]


class VerifyParallelTests(unittest.TestCase):
    def test_serial_and_process_results_identical_and_ordered(self):
        rows = synthetic_rows()
        with tiny_tokenizer_module() as root:
            serial = collect(rows, root, 1)
            parallel = collect(rows, root, 2)
        self.assertEqual(serial, parallel)
        self.assertEqual([item["row"]["row_number"] for item in parallel], list(range(7)))
        self.assertEqual([item["normalized_question"] for item in parallel],
                         [f"Synthetic question {i}?" for i in range(7)])
        self.assertEqual(sum(item["row"]["total_tokens"] for item in parallel), 35)

    def test_same_mask_failure_in_serial_and_process(self):
        rows = synthetic_rows()
        rows[3]["labels"][0] = 1
        with tiny_tokenizer_module() as root:
            for workers in (1, 2):
                with self.assertRaisesRegex(ValueError, "^VERIFY_CE_MASK_MISMATCH$"):
                    collect(copy.deepcopy(rows), root, workers)

    def test_same_full_question_exclusion_in_serial_and_process(self):
        rows = synthetic_rows()
        rows[2]["answer"] += " Complete unrelated GPQA synthetic question? tail"
        with tiny_tokenizer_module() as root:
            for workers in (1, 2):
                with self.assertRaisesRegex(ValueError, "^VERIFY_GPQA_REMAINS$"):
                    collect(copy.deepcopy(rows), root, workers)


if __name__ == "__main__":
    unittest.main()
