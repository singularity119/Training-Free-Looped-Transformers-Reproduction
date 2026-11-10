import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('phase14_gpqa_worker',
    Path(__file__).resolve().parents[1]/'scripts/loopscope/phase14_gpqa_worker.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)


class CacheDiagnosticTests(unittest.TestCase):
    def test_failure_evidence_is_saved_before_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'cache_diagnostic.json'
            steps = [{'step': i, 'allclose': i != 0, 'argmax_equal': True,
                      'finite': True, 'topology_valid': True} for i in range(3)]
            with self.assertRaises(ValueError):
                WORKER.close_cache_diagnostic(path, steps)
            result = json.loads(path.read_text())
            self.assertEqual(result['status'], 'FAILED')
            self.assertEqual(result['compared_steps'], 3)
            self.assertEqual(result['atol'], .125)
            self.assertEqual(result['rtol'], .02)
            self.assertEqual(result['steps'], steps)

    def test_deferred_failure_stays_failed_in_saved_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'cache_diagnostic.json'
            steps = [{'step': i, 'allclose': i != 2, 'argmax_equal': True,
                      'finite': True, 'topology_valid': True} for i in range(3)]
            report = WORKER.close_cache_diagnostic(path, steps, enforce=False)
            self.assertEqual(report['status'], 'FAILED')
            self.assertEqual(json.loads(path.read_text())['status'], 'FAILED')
            self.assertNotIn('acceptance', json.loads(path.read_text()))


if __name__ == '__main__':
    unittest.main()
