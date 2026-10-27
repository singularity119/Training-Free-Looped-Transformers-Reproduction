import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/loopscope'))
import phase11_d14_start as start


class StartTests(unittest.TestCase):
    def test_resume_without_explicit_release_stops_before_install_or_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'experiment.json').write_text(json.dumps({'resume_source': {
                'task_id': 4985562, 'model_training_job_id': 4417447, 'source_commit': 'old'}}))
            with patch.dict(start.os.environ, {'LOCAL_RANK': '0'}, clear=True), \
                    patch.object(sys, 'argv', ['start', '--root', str(root)]), \
                    patch.object(start, 'run_step') as run:
                with self.assertRaises(FileNotFoundError):
                    start.main()
                run.assert_not_called()

    def test_packed_resume_validates_final_old_snapshot_before_formal_then_closure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            write(root / 'receipt.json', {'modelTrainingJobId': 2})
            write(root / 'experiment.json', {'source_commit': 'new', 'model_mount': '/model',
                'total_cards': 8, 'packing': 2, 'model_provenance': {}, 'reference_pool_mount': '/old/pool.json',
                'reference_gold_mount': '/old/sealed/gold.jsonl',
                'resume_source': {'task_id': 4985562, 'model_training_job_id': 4417447,
                                  'source_commit': 'old'}})
            write(root / 'resume-release.json', {'user_stop_notification_received': True,
                'confirmed_status': 'STOPPED', 'source_task_id': 4985562,
                'source_model_training_job_id': 4417447, 'source_commit': 'old'})
            with tarfile.open(root / 'runtime.tar.gz', 'w:gz') as archive:
                data = json.dumps({'source_commit': 'new'}).encode()
                item = tarfile.TarInfo('bundle-info.json'); item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
            write(root / 'plan-synthetic.json', {'tasks': [{'jobs': [{'run_root': str(root / 'synthetic')}]}]})
            write(root / 'synthetic/summary.json', {'status': 'RAW_COMPLETE', 'count': 1})
            commands = []
            with patch.dict(start.os.environ, {'LOCAL_RANK': '0', 'RANK': '0', 'WORLD_SIZE': '8'}, clear=True), \
                    patch.object(sys, 'argv', ['start', '--root', str(root)]), \
                    patch.object(start.importlib.metadata, 'distributions', return_value=[]), \
                    patch.object(start, 'run_step', side_effect=lambda c, d, **kw: commands.append(c)), \
                    patch.object(start, 'wait_file'):
                start.main()
            resume_index = next(i for i, c in enumerate(commands) if 'prepare_phase11_d14_resume.py' in ' '.join(c))
            formal_index = next(i for i, c in enumerate(commands) if str(root / 'resume/plan-formal.json') in c)
            closure_index = next(i for i, c in enumerate(commands) if '--registry' in c)
            gold_index = next(i for i, c in enumerate(commands) if '--gold' in c)
            self.assertLess(resume_index, formal_index)
            self.assertLess(formal_index, closure_index)
            self.assertLess(closure_index, gold_index)
            self.assertIn(str(root / 'resume/registry-formal.json'), commands[closure_index])
            smoke = json.loads((root / 'launch/formal-attempt1/runtime-smoke.json').read_text())
            self.assertEqual((smoke['workers'], smoke['physical_cards'], smoke['packing']), (16, 8, 2))

    def test_two_node_barriers_precede_gold_scoring(self):
        for rank, cards in ((0, 4), (0, 8), (0, 16), (8, 16)):
            with self.subTest(rank=rank, cards=cards), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                def write(path, value):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(value))
                write(root / 'receipt.json', {'modelTrainingJobId': 1})
                write(root / 'experiment.json', {'source_commit': 'source', 'model_mount': '/model', 'total_cards': cards,
                    'reference_pool_mount': '/old/gold-free-pool.json', 'reference_gold_mount': '/old/sealed/gold.jsonl', 'model_provenance': {}})
                with tarfile.open(root / 'runtime.tar.gz', 'w:gz') as archive:
                    data = json.dumps({'source_commit': 'source'}).encode()
                    item = tarfile.TarInfo('bundle-info.json')
                    item.size = len(data)
                    archive.addfile(item, io.BytesIO(data))
                write(root / 'plan-synthetic.json', {'tasks': [{'jobs': [{'run_root': str(root / 'synthetic-summary')}]}]})
                write(root / 'synthetic-summary/summary.json', {'status': 'RAW_COMPLETE', 'count': 1})
                commands, barriers = [], []
                def run(command, deadline, **kwargs):
                    commands.append(command)
                    if 'analyze_phase11_d14.py' in ' '.join(command):
                        self.assertIn('formal node completion', barriers)
                def wait(path, deadline, description):
                    barriers.append(description)
                    if description == 'both-node synthetic validation':
                        write(path, {'status': 'RUNTIME_SMOKE_COMPLETE'})
                with patch.dict(start.os.environ, {'LOCAL_RANK': '0', 'RANK': str(rank), 'WORLD_SIZE': str(cards)}, clear=True), \
                        patch.object(sys, 'argv', ['start', '--root', str(root)]), \
                        patch.object(start.importlib.metadata, 'distributions', return_value=[]), \
                        patch.object(start, 'run_step', side_effect=run), \
                        patch.object(start, 'wait_file', side_effect=wait):
                    start.main()
                launch = [c for c in commands if 'phase11_d14_launch.py' in ' '.join(c)]
                self.assertEqual(len(launch), 2)
                if rank == 0:
                    self.assertEqual(barriers.count('synthetic node completion'), max(1, cards // 8))
                    self.assertEqual(barriers.count('formal node completion'), max(1, cards // 8))
                    self.assertEqual(json.loads((root / 'launch/formal-attempt1/runtime-smoke.json').read_text())['workers'], cards)
                    self.assertEqual(len([c for c in commands if '--gold' in c]), 1)
                else:
                    self.assertIn('rank-zero closure and scoring', barriers)
                    self.assertFalse(any('--gold' in c or '--reference-pool' in c for c in commands))


if __name__ == '__main__':
    unittest.main()
