import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('score_sealed', Path(__file__).with_name('score_sealed.py'))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)

class ScoringChecks(unittest.TestCase):
    def test_paired_outcomes_have_fixed_denominator(self):
        # Both directions and all nine transition categories occur exactly once.
        pairs = [(t, r) for t in 'CWU' for r in 'CWU']
        target = {str(i): t for i, (t, r) in enumerate(pairs)}
        reference = {str(i): r for i, (t, r) in enumerate(pairs)}
        result = s.pair_stats(target, reference)
        self.assertEqual((result['N'], result['gain'], result['loss'], result['net']), (9, 2, 2, 0))
        self.assertEqual(result['delta_pp'], 0)
        self.assertTrue(all(result[f'target_{t}_reference_{r}'] == 1 for t, r in pairs))
        reference['1'] = 'C'  # removes one target-C/reference-W gain
        result = s.pair_stats(target, reference)
        self.assertEqual((result['gain'], result['loss']), (1, 2))
        self.assertAlmostEqual(result['delta_pp'], -100/9)

    def test_incomplete_predictions_never_open_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'seal.json').write_text(json.dumps({'gold_read': False, 'rows': s.TOTAL}))
            predictions, history, gold = p/'predictions.jsonl', p/'history.jsonl', p/'gold.jsonl'
            visited = []
            def reader(path):
                visited.append(path)
                if path == gold:
                    self.fail('gold opened before completeness barrier')
                return []
            with patch.object(s, 'read_jsonl', side_effect=reader):
                with self.assertRaisesRegex(ValueError, 'predictions must contain'):
                    s.run(predictions, history, gold, p/'output')
            self.assertNotIn(gold, visited)
            self.assertFalse((p/'output').exists())

    def test_reference_and_missing_timing_contract(self):
        self.assertEqual(s.svd_name('current_t', 0.5), 'C2')
        self.assertEqual(s.svd_name('fixed_t0', 0.9), 'K2_fixed_t0_lambda0.9')
        self.assertIsNone(s.svd_name('current_t', 1.0))
        self.assertIsNone(s.svd_name('fixed_t0', 1.0))
        stats = s.timing_stats([{'direction_fit_ms': 2.0}, {}])
        self.assertEqual(stats['direction_fit_ms_observed_rows'], 1)
        self.assertIsNone(stats['direction_fit_ms_sum'])
        self.assertIsNone(stats['elapsed_seconds_sum'])

if __name__ == '__main__':
    unittest.main()
