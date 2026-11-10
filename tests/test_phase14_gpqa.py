import unittest
import tempfile
from pathlib import Path

from tflt.loopscope.phase14_gpqa import (parse_final_answer, termination, prepare_row,
                                       persist_record, seal_group)


class ProtocolTests(unittest.TestCase):
    def test_strict_last_line(self):
        for text, answer in [('reason\nFinal answer: A', 'A'), ('Final answer:\tD.\n ', 'D'),
                             ('Final answer:B', 'B'), ('Final answer: C\nextra', None),
                             ('Answer: A', None), ('Final answer: (A)', None),
                             ('Final answer: A or B', None), ('', None),
                             ('final answer: A', None)]:
            self.assertEqual(parse_final_answer(text), answer)

    def test_termination(self):
        self.assertFalse(termination([12, 151645])['truncated'])
        self.assertTrue(termination([12]*8192)['truncated'])
        with self.assertRaises(ValueError):
            termination([12])
        with self.assertRaises(ValueError):
            termination([151643, 12, 151645])

    def test_prompt_single_user(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                self.messages = messages
                assert add_generation_prompt
                return [1, 2] if tokenize else 'rendered'
            def encode(self, text, add_special_tokens):
                assert not add_special_tokens
                return [1, 2]
        tokenizer = Tokenizer()
        row = prepare_row({'question': 'synthetic?', 'choices': ['one', 'two', 'three', 'four']}, tokenizer)
        self.assertEqual(len(tokenizer.messages), 1)
        self.assertEqual(tokenizer.messages[0]['role'], 'user')
        self.assertIn('A. one\nB. two\nC. three\nD. four', row['user_message'])

    def test_seal_missing_and_invalid_are_not_unparsed(self):
        rows = [{'source_index': i, 'identity': 'synthetic:'+str(i), 'input_ids': [1]}
                for i in range(448)]
        with tempfile.TemporaryDirectory() as directory:
            record = {'schema': 'loopscope.phase14.gpqa.raw.v1', 'status': 'OK',
                'mode': 'formal', 'group_id': 'CE', 'identity': 'synthetic:0',
                'source_index': 0, 'input_token_ids': [1], 'target_gold_loaded': False,
                'generated_token_ids': [151645], 'generated_text': 'unparsed',
                **termination([151645])}
            path = persist_record(directory, 'first', 0, record)
            summary, sealed = seal_group(directory, 'CE', rows, ['first'])
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['valid'], 1)
            self.assertEqual(len(summary['missing_indices']), 447)
            self.assertIsNone(sealed[0]['answer'])
            Path(path).write_text('{')
            summary, sealed = seal_group(directory, 'CE', rows, ['first'])
            self.assertEqual(summary['valid'], 0)
            self.assertEqual(len(summary['invalid']), 1)


if __name__ == '__main__':
    unittest.main()
