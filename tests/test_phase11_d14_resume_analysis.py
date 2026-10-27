"""Pure-Python closure tests; fixtures contain no real GPQA output or gold."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/loopscope'))
import analyze_phase11_d14 as analyzer
from tflt.loopscope.phase11_d14 import CELLS, SEED, selected_cells


SCHEMA = 'loopscope.phase11.thinking2507.full_registry.v1'


def fixture(resume=True):
    cells = selected_cells()
    rows = [{'identity': f'synthetic-fixture:{i}', 'choices': ['a', 'b', 'c', 'd'],
             'input_ids': [10, i], 'prompt': f'fixture {i}'} for i in range(448)]
    pool = {'rows': rows, 'test_identities': [r['identity'] for r in rows],
            'think_open_id': 1, 'think_close_id': 2}
    files = {'/old/pool.json': pool, '/new/pool.json': copy.deepcopy(pool)}
    source_jobs, jobs = [], []

    def job(key, source, root, indices, pool_path):
        return {'cell_key': key, 'cell_id': cells[key]['cell_id'], 'seed': SEED,
                'source_commit': source, 'prompt_mode': 'thinking',
                'damping_scope': cells[key]['damping_scope'], 'pool': pool_path,
                'run_root': root, 'indices': indices, 'synthetic': False, 'engineering': False}

    def add_records(binding_job, indices, summary):
        meta = analyzer.metadata(binding_job, cells[binding_job['cell_key']], pool)
        root = binding_job['run_root']
        if summary:
            files[root + '/summary.json'] = {'status': 'RAW_COMPLETE', 'metadata': meta,
                                            'count': len(binding_job['indices'])}
        for i in indices:
            files[root + f'/complete/{i:06d}.json'] = {
                'record': {'identity': rows[i]['identity'], 'canonical_index': i,
                    'generated_token_count': 3, 'end_reason': 'eos', 'actual_seed': SEED + i,
                    'thinking2507_binding': meta,
                    'final_span': {'prediction_index': 0, 'final_text': 'fixture'}},
                'telemetry': {'elapsed_seconds': 1, 'peak_allocated_bytes': 1,
                    'peak_reserved_bytes': 2, 'thinking2507_binding': meta}}

    for key in CELLS:
        old_jobs = [job(key, 'old-source', f'/old/runs/formal/worker-{rank}/{key}',
                        list(range(rank, 448, 2)), '/old/pool.json') for rank in range(2)]
        source_jobs.extend(copy.deepcopy(old_jobs))
        if resume:
            reused = dict(copy.deepcopy(old_jobs[0]), indices=[0, 2],
                          reuse_source_job=copy.deepcopy(old_jobs[0]))
            jobs.append(reused)
            # An incomplete old job has no root summary, only validated individual outputs.
            add_records(old_jobs[0], [0, 2], False)
        new = job(key, 'new-source', f'/new/runs/formal/worker-0/{key}',
                  [i for i in range(448) if not resume or i not in (0, 2)], '/new/pool.json')
        jobs.append(new)
        add_records(new, new['indices'], True)
    registry = {'schema': SCHEMA, 'jobs': jobs}
    if resume:
        registry['resume_provenance'] = {
            'source_commit': 'old-source', 'new_source_commit': 'new-source',
            'source_registry': {'schema': SCHEMA, 'jobs': source_jobs},
            'old_root': '/old', 'new_root': '/new',
            'reuse_validation': 'TOKENIZER_VALIDATED_GOLD_FREE'}
    return registry, files


class ResumeAnalysisTests(unittest.TestCase):
    def load(self, registry, files, calls=None):
        def read(path):
            return files[str(path)]
        def validate(index, record, telemetry, meta, pool, tokenizer):
            if record['thinking2507_binding'] != meta or telemetry['thinking2507_binding'] != meta:
                raise ValueError('fixture detects changed original raw binding')
            if calls is not None:
                calls.append((index, meta))
        with patch.object(analyzer, 'read', side_effect=read), \
                patch.object(analyzer, 'validate_pool', side_effect=lambda pool: pool), \
                patch.object(analyzer, 'validate_bundle', side_effect=validate):
            return analyzer.load_all(registry, object())

    def test_resume_preserves_original_full_job_binding_and_closes_all_items(self):
        registry, files = fixture()
        calls = []
        data, pool = self.load(registry, files, calls)
        self.assertEqual({key: len(rows) for key, rows in data.items()}, {key: 448 for key in CELLS})
        self.assertEqual(len(calls), 1344)
        reused_metadata = [meta for index, meta in calls if meta['source_commit'] == 'old-source']
        self.assertEqual(len(reused_metadata), 6)
        self.assertTrue(all(meta['indices'] == list(range(0, 448, 2)) for meta in reused_metadata))
        self.assertTrue(all(meta['run_root'].startswith('/old/') for meta in reused_metadata))
        self.assertTrue(all('final_text' not in r for rows in data.values() for r in rows))
        self.assertEqual(pool['test_identities'], [f'synthetic-fixture:{i}' for i in range(448)])

    def test_reuse_must_belong_to_declared_original_registry(self):
        registry, files = fixture()
        registry['resume_provenance']['source_registry']['jobs'].pop(0)
        with self.assertRaisesRegex(ValueError, 'absent from original'):
            self.load(registry, files)

    def test_reuse_cannot_change_source_or_expand_original_indices(self):
        for field, value in (('source_commit', 'other-source'), ('indices', [0, 1, 2])):
            with self.subTest(field=field):
                registry, files = fixture()
                registry['jobs'][0][field] = value
                with self.assertRaisesRegex(ValueError, 'binding or expanded indices'):
                    self.load(registry, files)

    def test_duplicate_reuse_entry_is_rejected(self):
        registry, files = fixture()
        registry['jobs'].insert(1, copy.deepcopy(registry['jobs'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate run root'):
            self.load(registry, files)

    def test_duplicate_cell_index_across_old_and_new_is_rejected(self):
        registry, files = fixture()
        new = registry['jobs'][1]
        new['indices'].insert(0, 0)
        meta = analyzer.metadata(new, selected_cells()[new['cell_key']], files[new['pool']])
        files[new['run_root'] + '/summary.json'].update(metadata=meta, count=len(new['indices']))
        with self.assertRaisesRegex(ValueError, 'duplicate cell/index'):
            self.load(registry, files)

    def test_new_resume_job_requires_declared_source_and_new_formal_root(self):
        for field, value in (('source_commit', 'other-source'), ('run_root', '/elsewhere/new')):
            with self.subTest(field=field):
                registry, files = fixture()
                registry['jobs'][1][field] = value
                with self.assertRaisesRegex(ValueError, 'new resume job source or formal run root'):
                    self.load(registry, files)

    def test_reuse_run_root_must_remain_under_declared_old_root(self):
        registry, files = fixture()
        registry['resume_provenance']['old_root'] = '/different-old-run'
        with self.assertRaisesRegex(ValueError, 'reuse source or run root'):
            self.load(registry, files)

    def test_explicit_resume_does_not_require_unused_old_source_records(self):
        registry, files = fixture(False)
        original_registry, _ = fixture()
        registry['resume_provenance'] = original_registry['resume_provenance']
        data, _ = self.load(registry, files)
        self.assertEqual(sum(len(rows) for rows in data.values()), 1344)

    def test_resume_rejects_changed_inputs_or_unvalidated_manifest(self):
        registry, files = fixture()
        files['/new/pool.json']['rows'][0]['choices'] = ['b', 'a', 'c', 'd']
        with self.assertRaisesRegex(ValueError, 'different canonical prompts or options'):
            self.load(registry, files)
        registry, files = fixture()
        registry['resume_provenance']['reuse_validation'] = 'NOT_VALIDATED'
        with self.assertRaisesRegex(ValueError, 'gold-free resume provenance'):
            self.load(registry, files)

    def test_plain_registry_retains_single_source_and_complete_summary_rules(self):
        registry, files = fixture(False)
        data, _ = self.load(registry, files)
        self.assertEqual(sum(len(rows) for rows in data.values()), 1344)
        second = registry['jobs'][1]
        second['source_commit'] = 'second-source'
        meta = analyzer.metadata(second, selected_cells()[second['cell_key']], files[second['pool']])
        files[second['run_root'] + '/summary.json']['metadata'] = meta
        for i in second['indices']:
            bundle = files[second['run_root'] + f'/complete/{i:06d}.json']
            bundle['record']['thinking2507_binding'] = meta
            bundle['telemetry']['thinking2507_binding'] = meta
        with self.assertRaisesRegex(ValueError, 'producer revisions differ'):
            self.load(registry, files)
        registry, files = fixture(False)
        files[registry['jobs'][0]['run_root'] + '/summary.json']['status'] = 'INCOMPLETE'
        with self.assertRaisesRegex(ValueError, 'incomplete raw root'):
            self.load(registry, files)

    def test_reuse_without_manifest_and_missing_population_are_rejected(self):
        registry, files = fixture()
        del registry['resume_provenance']
        with self.assertRaisesRegex(ValueError, 'requires explicit resume'):
            self.load(registry, files)
        registry, files = fixture()
        registry['jobs'] = registry['jobs'][1:]
        with self.assertRaisesRegex(ValueError, 'full 448 identities missing'):
            self.load(registry, files)


if __name__ == '__main__':
    unittest.main()
