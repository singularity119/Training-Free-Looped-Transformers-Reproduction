"""Regression coverage for the CPU seal's observed runtime failures."""
import importlib.util
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_offline_parser_import_does_not_attempt_torch():
    script = '''
import sys, importlib.abc
attempts=[]
class Observe(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            attempts.append(fullname)
            raise ImportError('offline parser must not load torch')
sys.meta_path.insert(0, Observe())
import tflt.loopscope.phase12_followup_acquisition
import tflt.loopscope.phase12_followup_scoring
import tflt.loopscope.phase12_followup_scoring_logic
import tflt.loopscope.phase12_followup_scoring_knowledge
assert not attempts, attempts
assert 'tflt.wrapper' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_model_api_is_lazy_but_preserved():
    script = '''
import sys, types, tflt
assert 'tflt.wrapper' not in sys.modules
fake=types.ModuleType('tflt.wrapper')
fake.apply_loop_wrapper=object();fake.looped_model=object()
sys.modules['tflt.wrapper']=fake
assert tflt.apply_loop_wrapper is fake.apply_loop_wrapper
assert tflt.looped_model is fake.looped_model
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_seal_blocks_nested_engineering_errors_but_keeps_format_failures():
    spec = importlib.util.spec_from_file_location('cpu_seal', ROOT/'scripts/loopscope/phase12_cpu_seal.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.engineering_errors({'extraction_status':'ok', 'author_control':{'extraction_status':'PARSER_ERROR'}})
    assert module.engineering_errors({'extraction_status':'OUTER_TIMEOUT'})
    assert not module.engineering_errors({'extraction_status':'no_complete_json'})
    assert not module.engineering_errors({'extraction_status':'ambiguous_final'})
