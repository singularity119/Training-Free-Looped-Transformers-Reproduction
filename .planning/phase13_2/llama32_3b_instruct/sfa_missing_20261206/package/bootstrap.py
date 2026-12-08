"""Start the single-card Llama worker in its frozen Lingjing environment."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

remote = Path('/jindofs_temp/users/557030/tflt/ll32sfa12fill01')
with tempfile.TemporaryDirectory(prefix='ll32-sfa-gap-') as tmp:
    local = Path(tmp)
    shutil.copytree(remote / 'runtime', local / 'runtime')
    for name in ('launch.py', 'items.json', 'setup_cu121.sh'):
        shutil.copyfile(remote / name, local / name)
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false')
    venv = local / 'venv'
    subprocess.run(['bash', str(local/'setup_cu121.sh'), sys.executable, str(venv)], env=env, check=True)
    subprocess.run([str(venv/'bin/python'), str(local/'launch.py')], env=env, check=True)
