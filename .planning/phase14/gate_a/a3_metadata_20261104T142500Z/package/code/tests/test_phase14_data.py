"""Tiny synthetic checks for the Phase 14 data contract; no real data access."""

import contextlib
import io
import unittest

from tflt.loopscope.phase14_data import (
    ExactDeduplicator, GPQAMatcher, budget_prefix, field_failures,
    normalize_text, render_messages, row_identity, stratified_split,
    tokenize_record, validate_gpqa_pool,
)


def row(number=0, **changes):
    value = dict(id=row_identity("synthetic-revision", number), row_number=number,
                 subject="physics", source="synthetic", question="Synthetic question?",
                 answer="Synthetic explanation.", reference_answer=" result ")
    value.update(changes)
    return value


class TinyTokenizer:
    """Character tokens plus one explicit EOS; includes template trailing newline."""

    eos_token = "<EOS>"
    eos_token_id = 1000000

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        tokens = []
        while text:
            if text.startswith(self.eos_token):
                tokens.append(self.eos_token_id)
                text = text[len(self.eos_token):]
            else:
                tokens.append(ord(text[0]))
                text = text[1:]
        return tokens

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        prefix = "USER\n" + messages[0]["content"] + "\nASSISTANT\n"
        if add_generation_prompt:
            assert len(messages) == 1
            return prefix
        assert len(messages) == 2
        return prefix + messages[1]["content"] + self.eos_token + "\n"


class Phase14DataTests(unittest.TestCase):
    def test_exact_subject_and_nonempty_fields(self):
        self.assertFalse(any(field_failures(row()).values()))
        for subject in (None, ""):
            flags = field_failures(row(subject=subject))
            self.assertTrue(flags["subject_missing"])
            self.assertFalse(flags["subject_unknown"])
        for subject in ("Physics", " physics", "mathematics", " "):
            self.assertTrue(field_failures(row(subject=subject))["subject_unknown"])
        for subject in ("physics", "chemistry", "biology"):
            self.assertFalse(any(field_failures(row(subject=subject)).values()))
        for field in ("question", "answer", "reference_answer"):
            for value in (None, "", " \n\t", 0):
                self.assertTrue(field_failures(row(**{field: value}))[field + "_empty_or_nonstring"])

    def test_normalization_preserves_scientific_content(self):
        self.assertEqual(normalize_text("  Cafe\u0301\r\nNOT\t x² ≤ 2.0 m/s! "),
                         "Café NOT x² ≤ 2.0 m/s!")
        self.assertNotEqual(normalize_text("NOT x=2"), normalize_text("x=2"))
        self.assertNotEqual(normalize_text("A 2.0 m"), normalize_text("a 20 m"))

    def test_gpqa_full_question_matching_not_options_or_reverse(self):
        pool = [dict(identity="synthetic-1", question="Complete synthetic question?",
                     choices=["red", "blue", "green", "white"])]
        questions, stats = validate_gpqa_pool(pool, expected_count=1)
        self.assertEqual(stats["unique_identities"], 1)
        matcher = GPQAMatcher(questions)
        exact = matcher.matches(row(question="Complete\nsynthetic question?"))
        self.assertTrue(exact["gpqa_question_exact"])
        self.assertTrue(exact["gpqa_contains_question"])
        for field in ("question", "answer", "reference_answer"):
            matches = matcher.matches(row(**{field: "prefix Complete synthetic question? suffix"}))
            self.assertTrue(matches["gpqa_contains_" + field])
        self.assertFalse(any(matcher.matches(row(question="Complete synthetic")).values()))
        different = row(question="Different synthetic question?", choices=pool[0]["choices"])
        self.assertFalse(any(matcher.matches(different).values()))
        with self.assertRaisesRegex(ValueError, "GPQA_DUPLICATE_IDENTITY"):
            validate_gpqa_pool(pool * 2, expected_count=2)

    def test_earliest_row_dedup_and_readable_identity(self):
        dedup = ExactDeduplicator()
        self.assertTrue(dedup.add(row(3)))
        self.assertFalse(dedup.add(row(7, question=" Synthetic\nquestion? ", answer="Other explanation.")))
        self.assertFalse(dedup.add(row(9)))
        self.assertEqual(dedup.summary(), dict(unique_questions=1, duplicate_rows=2,
                                              multiple_answer_groups=1))
        self.assertEqual(row_identity("fixed-revision", 7), "megascience:fixed-revision:train:7")
        with self.assertRaisesRegex(ValueError, "NONINCREASING_SOURCE_ROW_ORDER"):
            dedup.add(row(2))

    def test_stratified_split_stable_conserving_and_singleton(self):
        records = [row(i, subject="biology" if i < 5 else "physics") for i in range(10)]
        train, dev, summary = stratified_split(records, dev_size=3)
        train2, dev2, summary2 = stratified_split(list(reversed(records)), dev_size=3)
        self.assertEqual((train, dev, summary), (train2, dev2, summary2))
        self.assertEqual(len(train), 7)
        self.assertEqual(len(dev), 3)
        self.assertFalse({r["id"] for r in train} & {r["id"] for r in dev})
        self.assertEqual({r["id"] for r in train + dev}, {r["id"] for r in records})
        # Equal remainders award the extra dev member to lexicographic biology.
        self.assertEqual({s["subject"]: s["dev"] for s in summary["strata"]},
                         {"biology": 2, "physics": 1})
        small = [row(0, subject="biology"), row(1), row(2)]
        train, dev, summary = stratified_split(small, dev_size=2)
        self.assertIn(small[0], train)
        self.assertEqual(summary["dev_shortfall_singletons"], 1)
        self.assertEqual(len(train) + len(dev), 3)

    def test_complete_answer_template_mask_and_causal_shift(self):
        sample = row(answer="Original Final answer: older.\n" + "x" * 9000,
                     reference_answer="  final value  ")
        messages = render_messages(sample)
        self.assertEqual(messages[1]["content"], sample["answer"] + "\n\nFinal answer: final value")
        tokens = tokenize_record(TinyTokenizer(), sample)
        start, end = tokens["prompt_tokens"], tokens["supervised_end"]
        self.assertGreater(tokens["total_tokens"], 8192)
        self.assertEqual(tokens["total_tokens"], len(tokens["input_ids"]))
        self.assertTrue(all(label == -100 for label in tokens["labels"][:start]))
        self.assertEqual(tokens["labels"][start:end], tokens["input_ids"][start:end])
        self.assertEqual(tokens["labels"][end - 1], TinyTokenizer.eos_token_id)
        self.assertTrue(all(label == -100 for label in tokens["labels"][end:]))
        shifted = tokens["labels"][1:]
        self.assertEqual(shifted[start - 1], ord("O"))
        self.assertEqual(sum(label != -100 for label in shifted), tokens["supervised_tokens"])
        self.assertEqual(tokens["supervised_tokens"], len(messages[1]["content"]) + 1)

    def test_budget_is_minimal_full_sample_prefix_and_no_repeat(self):
        records = [dict(id=str(i), supervised_tokens=n, total_tokens=n + 3)
                   for i, n in enumerate((4, 5, 6, 7))]
        prefix, summary = budget_prefix(records, target=10)
        self.assertEqual(prefix, records[:3])
        self.assertEqual(summary["supervised_tokens"], 15)
        self.assertLess(summary["overshoot_tokens"], prefix[-1]["supervised_tokens"])
        self.assertEqual(sum(r["supervised_tokens"] for r in prefix[:-1]), 9)
        prefix, summary = budget_prefix(records, target=100)
        self.assertEqual(prefix, records)
        self.assertFalse(summary["target_reached"])
        self.assertEqual(summary["supervised_tokens"], 22)

    def test_functions_emit_no_text_and_error_is_category_only(self):
        output = io.StringIO()
        marker = "SYNTHETIC_SECRET_MARKER"
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            tokenize_record(TinyTokenizer(), row(question=marker))
            with self.assertRaises(ValueError) as caught:
                render_messages(row(question=marker, answer=None))
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(str(caught.exception), "INVALID_RENDER_FIELDS")
        self.assertNotIn(marker, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
