"""Build an explicit runtime-only regular-file deployment artifact; no cloud actions."""
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[4]
PACKAGE = ROOT / 'package'
PACKAGE.mkdir(exist_ok=True)
assert not any(p.is_file() for p in PACKAGE.rglob('*')), 'do not overwrite a built package'
files = ['src/tflt/__init__.py', 'src/tflt/config.py', 'src/tflt/wrapper.py',
         'src/tflt/cache.py', 'src/tflt/strategies.py', 'src/tflt/loopscope/__init__.py']
modules = ['schema', 'phase2_schema', 'phase13_gpqa_retest', 'phase13_runner', 'phase13_runtime', 'phase12_pipeline',
           'phase12_data', 'phase11_runtime', 'phase11_adapter', 'phase11_accuracy',
           'phase11_panel', 'phase9_runtime', 'phase9_spectral_core', 'phase9_adapter', 'phase10_adapter']
files += ['src/tflt/loopscope/' + name + '.py' for name in modules]
files += ['scripts/loopscope/' + name + '.py' for name in
          ('phase13_gpqa_retest_start', 'phase13_gpqa_retest_worker', 'phase12_worker')]
for name in files:
    destination = PACKAGE / 'runtime' / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / name, destination)
for name in ('plan_manifest.json', 'runtime_config.json'):
    shutil.copyfile(ROOT / name, PACKAGE / name)
base = REPO / '.planning/phase13/gpqa_retest_20261104'
shutil.copyfile(base / 'prompt_v1.txt', PACKAGE / 'prompt_v1.txt')
shutil.copyfile(base / 'preparation/environment/setup_cu121.sh', PACKAGE / 'setup_cu121.sh')
shutil.copyfile(REPO / 'scripts/loopscope/phase13_gpqa_retest_bootstrap.py', PACKAGE / 'bootstrap.py')
(PACKAGE / 'inputs').mkdir()
shutil.copyfile(REPO.parent / '资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json',
                PACKAGE / 'inputs/instruct-pool.json')
evidence = dict(repository=str(REPO), branch=subprocess.check_output(['git','-C',str(REPO),'branch','--show-current'],text=True).strip(),
    commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
    files=[dict(path=str(p.relative_to(PACKAGE)), size=p.stat().st_size) for p in sorted(PACKAGE.rglob('*')) if p.is_file()],
    historical_dirty_retained=['src/tflt/__init__.py lazy import used as authorized'],
    unrelated_scoring_dirty_included=False, target_gold_loaded=False)
with (PACKAGE / 'source_files.json').open('x') as stream:
    json.dump(evidence,stream,indent=2)
print(json.dumps(dict(package=str(PACKAGE),files=len(evidence['files']),bytes=sum(f['size'] for f in evidence['files']))))
