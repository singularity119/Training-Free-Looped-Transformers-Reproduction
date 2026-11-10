import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('phase14_gpqa_reparse',
    Path(__file__).resolve().parents[1]/'scripts/loopscope/phase14_gpqa_reparse.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ExplicitFinalTests(unittest.TestCase):
    def test_clear_final_choices(self):
        for text, expected in [
            ('Reasoning\nFinal answer: A', 'A'), ('**Final Answer:** (B).', 'B'),
            ('Final answer: $\\boxed{C}$', 'C'), ('Answer is D', 'D'),
            ('reasoning mentions A and B\n(C)', 'C'), ('Thus, \\boxed{D}', 'D'),
            ('Final answer: blue', 'B'), ('reasoning\nblue', 'B'),
            ('最终答案：A', 'A'), ('Final answer: A\nA', 'A'),
            ('Final answer:\n\nB', 'B'), ('Answer: first analyze all options\nFinal answer: C', 'C'),
            ('Answer: first analyze all options\n**Final answer:** (B)', 'B'),
            ('Final answer: B. blue', 'B'), ('Final answer: (B) blue', 'B'),
            ('Final answer: B. This follows from conservation.', 'B'),
            ('Final answer: $\\boxed{\\text{B}}$', 'B'),
            ('Final answer: A\nFinal answer: B', 'B')]:
            self.assertEqual(MODULE.extract(text, ['red', 'blue', 'green', 'yellow'])['prediction'], expected, text)

    def test_ambiguous_or_unfinished_stays_unresolved(self):
        for text in ['A might work, but B is also possible.', 'Final answer: A or B',
                     'Final answer: A\nB', 'Final answer: A,B',
                     'Final answer: B. Or possibly C.', 'Final answer: B. If the assumption holds.',
                     'Consider option D next', 'Final answer: probably A', '',
                     'The answer should be whichever has the lower energy.']:
            self.assertIsNone(MODULE.extract(text, ['red', 'blue', 'green', 'yellow'])['prediction'], text)
        self.assertIsNone(MODULE.extract('blue', ['blue', 'blue', 'green', 'yellow'])['prediction'])
        self.assertIsNone(MODULE.extract('Final answer:\nB\nunfinished', ['red', 'blue', 'green', 'yellow'])['prediction'])


if __name__ == '__main__':
    unittest.main()
