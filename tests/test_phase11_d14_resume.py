import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/loopscope'))
import prepare_phase11_d14_resume as resume
from phase11_d14_launch import make_plan


class ResumeTests(unittest.TestCase):
    def fixture(self, directory):
        base = Path(directory)
        old, new = base / 'old', base / 'new'
        def write(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
        pool = {'rows': [{'i': i} for i in range(448)], 'test_identities': list(range(448)),
                'thinking2507_model_provenance': {'model': 'fixed'}}
        old_plan = make_plan(old / 'runs/formal', old / 'inputs/formal/thinking-pool.json', 'old', 8)
        write(old / 'registry-formal.json', old_plan['registry'])
        write(old / 'inputs/formal/thinking-pool.json', pool)
        write(new / 'inputs/formal/thinking-pool.json', pool)
        release = {'user_stop_notification_received': True, 'source_task_id': 4985562,
                   'source_model_training_job_id': 4417447, 'confirmed_status': 'STOPPED',
                   'source_commit': 'old'}
        write(new / 'resume-release.json', release)
        config = {'cloud_root': str(new), 'source_commit': 'new', 'total_cards': 8, 'packing': 2,
                  'resume_source': {'cloud_root': str(old), 'source_commit': 'old',
                                    'task_id': 4985562, 'model_training_job_id': 4417447}}
        self.write = write
        self.meta = lambda job, cell, pool: {'source': job['source_commit'], 'indices': job['indices']}
        job = old_plan['registry']['jobs'][0]
        run = Path(job['run_root'])
        write(run / 'command_args.json', self.meta(job, None, pool))
        write(run / 'complete/000000.json', {'record': {'canonical_index': 0}, 'telemetry': {}})
        write(run / 'complete/000008.json', {'record': {'canonical_index': 8}, 'telemetry': {}})
        return config, old_plan, old, new

    def call(self, config, output, validator=None):
        def validate(i, record, telemetry, meta, pool, tokenizer):
            if record['canonical_index'] != i:
                raise ValueError('identity differs')
        with patch.object(resume, 'validate_pool', side_effect=lambda p: p), \
                patch.object(resume, 'metadata', side_effect=self.meta), \
                patch.object(resume, 'validate_bundle', side_effect=validator or validate):
            return resume.prepare(config, object(), output)

    def test_reuse_original_binding_and_balance_only_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            config, original, old, new = self.fixture(directory)
            before = (old / 'runs/formal/worker-00/native/complete/000000.json').read_bytes()
            result = self.call(config, new / 'resume')
            self.assertEqual(result['reused_records'], 2)
            self.assertEqual(result['new_records'], 1342)
            plan = json.loads((new / 'resume/plan-formal.json').read_text())
            self.assertEqual(len(plan['tasks']), 16)
            jobs = plan['registry']['jobs']
            reused = [j for j in jobs if 'reuse_source_job' in j]
            self.assertEqual(reused[0]['reuse_source_job'], original['registry']['jobs'][0])
            self.assertEqual(reused[0]['source_commit'], 'old')
            self.assertEqual(reused[0]['indices'], [0, 8])
            new_native = [j for t in plan['tasks'] for j in t['jobs'] if j['cell_key'] == 'native']
            counts = [len(j['indices']) for j in new_native]
            self.assertLessEqual(max(counts) - min(counts), 1)
            self.assertFalse(any(i in (0, 8) for j in new_native for i in j['indices']))
            pairs = [(j['cell_key'], i) for j in jobs for i in j['indices']]
            self.assertEqual(len(pairs), len(set(pairs)))
            self.assertEqual(len(pairs), 1344)
            self.assertEqual(before, (old / 'runs/formal/worker-00/native/complete/000000.json').read_bytes())

    def test_no_user_release_prevents_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _, old, new = self.fixture(directory)
            release = json.loads((new / 'resume-release.json').read_text())
            release['user_stop_notification_received'] = False
            self.write(new / 'resume-release.json', release)
            with self.assertRaises(ValueError):
                self.call(config, new / 'resume')
            self.assertFalse((new / 'resume').exists())

    def test_generated_resume_registry_closes_with_original_and_new_records(self):
        import analyze_phase11_d14 as analyzer
        with tempfile.TemporaryDirectory() as directory:
            config, original, old, new = self.fixture(directory)
            def bundle(index):
                return {'record': {'canonical_index': index, 'identity': f'fixture:{index}',
                    'generated_token_count': 2, 'end_reason': 'eos', 'actual_seed': 20261018 + index,
                    'final_span': {'prediction_index': 0, 'final_text': 'diagnostic'}},
                    'telemetry': {'elapsed_seconds': 1, 'peak_allocated_bytes': 1, 'peak_reserved_bytes': 2}}
            for i in (0, 8):
                self.write(old / f'runs/formal/worker-00/native/complete/{i:06d}.json', bundle(i))
            self.call(config, new / 'resume')
            registry = json.loads((new / 'resume/registry-formal.json').read_text())
            for job in registry['jobs']:
                if 'reuse_source_job' in job:
                    continue
                self.write(Path(job['run_root']) / 'summary.json', {'status': 'RAW_COMPLETE',
                    'metadata': self.meta(job, None, None), 'count': len(job['indices'])})
                for i in job['indices']:
                    self.write(Path(job['run_root']) / f'complete/{i:06d}.json', bundle(i))
            with patch.object(analyzer, 'validate_pool', side_effect=lambda p: p), \
                    patch.object(analyzer, 'metadata', side_effect=self.meta), \
                    patch.object(analyzer, 'validate_bundle'):
                data, _ = analyzer.load_all(registry, object())
            self.assertEqual({key: len(rows) for key, rows in data.items()},
                             {key: 448 for key in resume.CELLS})

    def test_running_source_prevents_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _, old, new = self.fixture(directory)
            release = json.loads((new / 'resume-release.json').read_text())
            release['confirmed_status'] = 'RUNNING'
            self.write(new / 'resume-release.json', release)
            with self.assertRaises(ValueError):
                self.call(config, new / 'resume')

    def test_invalid_serialization_is_preserved_and_recomputed(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _, old, new = self.fixture(directory)
            invalid = old / 'runs/formal/worker-00/native/complete/000008.json'
            invalid.write_text('{')
            result = self.call(config, new / 'resume')
            self.assertEqual(result['reused_records'], 1)
            self.assertEqual(result['new_records'], 1343)
            self.assertEqual(invalid.read_text(), '{')
            self.assertEqual(len(result['invalid_serializations']), 1)

    def test_identity_drift_is_not_silently_recomputed(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _, old, new = self.fixture(directory)
            self.write(old / 'runs/formal/worker-00/native/complete/000008.json',
                       {'record': {'canonical_index': 99}, 'telemetry': {}})
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                self.call(config, new / 'resume')

    def test_input_or_model_drift_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _, old, new = self.fixture(directory)
            path = new / 'inputs/formal/thinking-pool.json'
            pool = json.loads(path.read_text())
            pool['rows'][0] = {'different': True}
            self.write(path, pool)
            with self.assertRaises(ValueError):
                self.call(config, new / 'resume')


if __name__ == '__main__':
    unittest.main()
