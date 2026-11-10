"""Tiny synthetic producer concurrency equivalence; never accesses real data."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/loopscope"))
import phase14_data as producer


class SyntheticTokenizer:
    eos_token = "<EOS>"
    eos_token_id = 1000000

    def encode(self, text, add_special_tokens=False):
        if "SYNTHETIC_TOKEN_FAILURE" in text:
            raise ValueError("Synthetic error with content must not cross IPC")
        ids = []
        while text:
            if text.startswith(self.eos_token):
                ids.append(self.eos_token_id)
                text = text[len(self.eos_token):]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        prefix = "USER\n" + messages[0]["content"] + "\nASSISTANT\n"
        return prefix if add_generation_prompt else prefix + messages[1]["content"] + self.eos_token + "\n"


def initialize_synthetic():
    producer._worker_tokenizer = SyntheticTokenizer()
    producer._worker_matcher = producer.core.GPQAMatcher(["Complete synthetic heldout question?"])


def synthetic_rows():
    rows = [{"subject": "physics", "source": "synthetic", "question": f"Synthetic train {i}?",
             "answer": "Synthetic solution.", "reference_answer": "value"} for i in range(8)]
    rows[1]["subject"] = "mathematics"
    rows[2]["answer"] = "Prefix Complete synthetic heldout question? Suffix"
    rows[3]["question"] = rows[0]["question"]
    rows[3]["answer"] = "SYNTHETIC_TOKEN_FAILURE"
    rows[5]["reference_answer"] = ""
    rows[7]["question"] = rows[6]["question"]
    return rows


def retained_and_removed(prepared):
    dedup = producer.core.ExactDeduplicator()
    retained, removed = [], []
    for number, result in enumerate(prepared):
        row = dict(result["row"], row_number=number,
                   id=producer.core.row_identity("synthetic", number))
        reason = result["reason"]
        if reason is None and not dedup.add(row):
            reason = "internal_duplicate"
        if reason is not None:
            removed.append((number, reason))
            continue
        if result["token_error"]:
            raise ValueError(result["token_error"])
        retained.append((row["id"], result["tokens"]))
    return retained, removed, dedup.summary()


class Phase14ParallelTests(unittest.TestCase):
    def run_preparation(self, workers):
        rows = synthetic_rows()
        batches = [copy.deepcopy(rows[i:i + 2]) for i in range(0, len(rows), 2)]
        return [row for batch in producer.ordered_parallel_batches(
            batches, workers, initialize_synthetic, (), producer.process_batch) for row in batch]

    def test_process_pool_matches_serial_order_flags_tokens_and_dedup(self):
        serial, parallel = self.run_preparation(1), self.run_preparation(2)
        self.assertEqual(serial, parallel)
        kept, removed, stats = retained_and_removed(parallel)
        self.assertEqual(retained_and_removed(serial), (kept, removed, stats))
        self.assertEqual([identity for identity, tokens in kept],
                         [producer.core.row_identity("synthetic", i) for i in (0, 4, 6)])
        self.assertEqual([number for number, reason in removed], [1, 2, 3, 5, 7])
        self.assertEqual(parallel[3]["token_error"], "WORKER_TOKENIZATION_FAILED")
        self.assertEqual(stats["duplicate_rows"], 2)

    def test_input_iterator_is_bounded(self):
        consumed = []

        def batches():
            for i in range(20):
                consumed.append(i)
                yield [synthetic_rows()[0]]

        prepared = producer.ordered_parallel_batches(
            batches(), 2, initialize_synthetic, (), producer.process_batch)
        try:
            self.assertEqual(len(next(prepared)), 1)
            self.assertLessEqual(len(consumed), 3)
        finally:
            prepared.close()


if __name__ == "__main__":
    unittest.main()
