import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('phase12_snapshot', Path(__file__).parents[1] / 'scripts/loopscope/phase12_snapshot.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SnapshotTests(unittest.TestCase):
    def setup_paths(self, directory):
        root = Path(directory)
        inputs = root / 'inputs'
        inputs.mkdir()
        for index, bench in enumerate(module.BENCHMARKS):
            (inputs / (bench + '.jsonl')).write_text(json.dumps({'identity': bench + '/0', 'benchmark': bench}) + '\n')
        run = root / 'live'
        path = run / 'runs/worker-00/records.jsonl'
        path.parent.mkdir(parents=True)
        record = {'identity': 'logiqa2/0', 'canonical_index': 0, 'cell_key': 'native', 'rank': 0,
                  'status': 'OK', 'raw_completion': 'Example', 'generated_token_ids': [1, 2],
                  'extraction': {'extraction_status': 'no_answer'}}
        return root, inputs, run, path, record

    def test_complete_success_preserved_partial_tail_ignored_live_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root, inputs, run, path, record = self.setup_paths(directory)
            original = json.dumps(record).encode() + b'\n' + b'{"status":'
            path.write_bytes(original)
            result = module.snapshot(run, root / 'snapshot', inputs, [0, 1])
            self.assertEqual(result['successful_records'], 1)
            self.assertEqual(result['workers'][0]['partial_tail_bytes_excluded'], 10)
            self.assertTrue(result['workers'][1]['source_missing'])
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual((root / 'snapshot/worker-00.jsonl').read_bytes(), json.dumps(record).encode() + b'\n')
            self.assertFalse(result['independent_oss_readback_verified'])
            self.assertFalse(result['stop_authorized'])
            with self.assertRaises(FileExistsError):
                module.snapshot(run, root / 'snapshot', inputs, [0])

    def test_failure_not_reused_and_malformed_complete_line_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root, inputs, run, path, record = self.setup_paths(directory)
            path.write_text(json.dumps({'status': 'ENGINEERING_FAILED'}) + '\n')
            result = module.snapshot(run, root / 'failed_snapshot', inputs, [0])
            self.assertEqual(result['successful_records'], 0)
            self.assertEqual(result['workers'][0]['engineering_failures_excluded'], 1)
            path.write_bytes(b'not-json\n')
            with self.assertRaises(json.JSONDecodeError):
                module.snapshot(run, root / 'broken_snapshot', inputs, [0])
            self.assertFalse((root / 'broken_snapshot/manifest.json').exists())

    def test_identity_rank_and_duplicate_records_rejected(self):
        for mode in ('identity', 'rank', 'duplicate'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root, inputs, run, path, record = self.setup_paths(directory)
                if mode == 'identity': record['identity'] = 'unknown'
                if mode == 'rank': record['rank'] = 8
                line = json.dumps(record) + '\n'
                path.write_text(line * (2 if mode == 'duplicate' else 1))
                with self.assertRaises(ValueError):
                    module.snapshot(run, root / 'snapshot', inputs, [0])


if __name__ == '__main__':
    unittest.main()
