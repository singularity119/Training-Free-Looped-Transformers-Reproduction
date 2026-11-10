"""Regression for observed eight-rank platform entry collision; no GPU required."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ENTRY = Path(__file__).resolve().parents[1] / 'scripts/loopscope/phase13_gpqa_retest_bootstrap.py'
spec = importlib.util.spec_from_file_location('gpqa_bootstrap', ENTRY)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class PlatformEntryTest(unittest.TestCase):
    def test_bootstrap_uses_local_source_and_no_bytecode_for_48_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'mounted-source'
            scripts = source / 'scripts/loopscope'
            scripts.mkdir(parents=True)
            (source / 'src').mkdir()
            (scripts / 'dependency.py').write_text('VALUE = 448\n')
            cache = scripts / '__pycache__'
            cache.mkdir()
            (cache / 'broken.pyc').write_bytes(b'truncated')
            (scripts / 'phase13_gpqa_retest_start.py').write_text('''
import os, pathlib, subprocess, sys
assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'
assert 'mounted-source' not in __file__
assert pathlib.Path(os.environ['PYTHONPATH']).is_dir()
probe = "import dependency,sys; assert dependency.VALUE == 448; assert sys.dont_write_bytecode"
children = [subprocess.Popen([sys.executable, '-c', probe], cwd=pathlib.Path(__file__).parent) for _ in range(48)]
assert all(child.wait(timeout=20) == 0 for child in children)
assert not list(pathlib.Path(__file__).parent.rglob('*.pyc'))
''')
            runtime = root / 'venv'
            (runtime / 'bin').mkdir(parents=True)
            (runtime / 'bin/python').symlink_to(sys.executable)
            evidence = root / 'evidence'
            config = dict(train_node_num=8, mode='formal', code_root=str(source),
                bootstrap_evidence_dir=str(evidence), base_python='bootstrap_interpreter',
                model_dir=str(root), active_gpu_indices=list(range(8)), packing=6,
                runtime_dir=str(runtime), wall_seconds=60)
            path = root / 'config.json'
            path.write_text(json.dumps(config))
            real_run = subprocess.run
            def fake_gpu(command, **kwargs):
                if command[0] == 'nvidia-smi':
                    return subprocess.CompletedProcess(command, 0, 'test GPU', '')
                return real_run(command, **kwargs)
            with patch.dict(os.environ, dict(RANK='0', LOCAL_RANK='0', WORLD_SIZE='8', LOCAL_WORLD_SIZE='8')):
                with patch.object(sys, 'argv', [str(ENTRY), '--config', str(path), '--execute']):
                    with patch.object(bootstrap.subprocess, 'run', side_effect=fake_gpu):
                        bootstrap.main()
            staged = Path(json.loads((evidence / 'source_staging.json').read_text())['local_source'])
            try:
                self.assertEqual((staged / 'scripts/loopscope/dependency.py').read_bytes(),
                                 (scripts / 'dependency.py').read_bytes())
                self.assertTrue((evidence / 'complete.json').exists())
                self.assertFalse(list(staged.rglob('*.pyc')))
                self.assertEqual((cache / 'broken.pyc').read_bytes(), b'truncated')
            finally:
                bootstrap.shutil.rmtree(staged.parent)

    def test_eight_platform_ranks_choose_exactly_one_coordinator(self):
        selected = []
        for rank in range(8):
            with patch.dict(os.environ, dict(RANK=str(rank), LOCAL_RANK=str(rank),
                    WORLD_SIZE='8', LOCAL_WORLD_SIZE='8'), clear=True):
                if bootstrap.is_coordinator({'train_node_num': 8}):
                    selected.append(rank)
        self.assertEqual(selected, [0])

    def test_nonzero_entries_do_not_touch_existing_evidence_or_start_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / 'bootstrap'
            evidence.mkdir()
            config = root / 'config.json'
            config.write_text(json.dumps({'train_node_num': 8, 'bootstrap_evidence_dir': str(evidence)}))
            children = [subprocess.Popen([sys.executable, str(ENTRY), '--config', str(config), '--execute'],
                env=dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='8', LOCAL_WORLD_SIZE='8'),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for rank in range(1, 8)]
            for child in children:
                stdout, stderr = child.communicate(timeout=10)
                self.assertEqual(child.returncode, 0, stderr)
                self.assertEqual(json.loads(stdout)['status'], 'NON_COORDINATOR_EXIT')
            self.assertEqual(list(evidence.iterdir()), [])

    def test_coordinator_rejects_wrong_topology(self):
        with patch.dict(os.environ, dict(RANK='0', LOCAL_RANK='0', WORLD_SIZE='16', LOCAL_WORLD_SIZE='8'), clear=True):
            with self.assertRaisesRegex(ValueError, 'one node'):
                bootstrap.is_coordinator({'train_node_num': 8})


if __name__ == '__main__':
    unittest.main()
