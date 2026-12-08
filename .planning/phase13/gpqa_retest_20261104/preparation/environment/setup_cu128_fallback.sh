#!/bin/bash
# PREPARATION ONLY. Requires recorded cu121 incompatibility and failed bounded repair.
# Preserve the official Rocky9 image's accelerator stack; do not install another torch.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Usage: bash setup_cu128_fallback.sh /absolute/vendor/python /fresh/local/venv' >&2
  exit 2
fi
base_python="$1"
runtime_dir="$2"
test ! -e "$runtime_dir"
"$base_python" -c 'import torch; assert torch.__version__ == "2.10.0+cu128", torch.__version__'
"$base_python" -m venv --system-site-packages "$runtime_dir"
runtime_python="$runtime_dir/bin/python"
"$base_python" - "$runtime_dir/accelerator-constraints.txt" <<'PY'
import importlib.metadata, sys
with open(sys.argv[1], 'x') as stream:
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata['Name']):
        name = dist.metadata['Name']
        if name.lower().replace('_','-').startswith(('torch','triton','nvidia','cuda','flash')):
            stream.write(f'{name}=={dist.version}\n')
PY
"$runtime_python" -m pip install 'transformers==4.51.3' 'jinja2==3.1.6' --constraint "$runtime_dir/accelerator-constraints.txt"
"$runtime_python" -m pip check
"$runtime_python" -m pip freeze > "$runtime_dir/installed_requirements.txt"
"$runtime_python" - "$runtime_dir/environment.json" <<'PY'
import importlib.metadata, json, pathlib, platform, sys
import torch, transformers
assert torch.__version__ == '2.10.0+cu128', torch.__version__
assert torch.version.cuda == '12.8', torch.version.cuda
assert transformers.__version__ == '4.51.3', transformers.__version__
for line in pathlib.Path(sys.argv[1]).with_name('accelerator-constraints.txt').read_text().splitlines():
    name, version = line.split('==')
    assert importlib.metadata.version(name) == version, name
from transformers import Qwen3ForCausalLM
with open(sys.argv[1], 'x') as stream:
    json.dump({'profile':'cu128', 'python':sys.version, 'executable':sys.executable,
               'platform':platform.platform(), 'torch':torch.__version__,
               'torch_file':torch.__file__, 'cuda_build':torch.version.cuda,
               'transformers':transformers.__version__, 'gpu_validation':'PENDING'}, stream, indent=2)
PY
echo "Runtime interpreter: $runtime_python"
