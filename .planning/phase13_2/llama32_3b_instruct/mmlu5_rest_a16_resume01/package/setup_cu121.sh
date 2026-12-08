#!/bin/bash
# PREPARATION ONLY: run in an authorized official cu121 container, never on host.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Usage: bash setup_cu121.sh /absolute/python3.10 /fresh/local/venv' >&2
  exit 2
fi
base_python="$1"
runtime_dir="$2"
test ! -e "$runtime_dir"
"$base_python" -c 'import sys; assert sys.version_info[:2] == (3,10), sys.version'
"$base_python" -m venv "$runtime_dir"
runtime_python="$runtime_dir/bin/python"
"$runtime_python" -m pip install 'pip==25.0.1'
"$runtime_python" -m pip install 'torch==2.3.1+cu121' --index-url https://download.pytorch.org/whl/cu121
"$runtime_python" -m pip install 'numpy==1.26.4' 'transformers==4.51.3' 'tokenizers==0.21.1' 'huggingface-hub==0.30.2' 'safetensors==0.5.3' 'jinja2==3.1.6'
"$runtime_python" -m pip check
"$runtime_python" -m pip freeze > "$runtime_dir/installed_requirements.txt"
"$runtime_python" - "$runtime_dir/environment.json" <<'PY'
import json, platform, sys
import torch, transformers
assert torch.__version__ == '2.3.1+cu121', torch.__version__
assert torch.version.cuda == '12.1', torch.version.cuda
assert transformers.__version__ == '4.51.3', transformers.__version__
from transformers import Qwen3ForCausalLM
with open(sys.argv[1], 'x') as stream:
    json.dump({'profile':'cu121', 'python':sys.version, 'executable':sys.executable,
               'platform':platform.platform(), 'torch':torch.__version__,
               'torch_file':torch.__file__, 'cuda_build':torch.version.cuda,
               'transformers':transformers.__version__, 'gpu_validation':'PENDING'}, stream, indent=2)
PY
echo "Runtime interpreter: $runtime_python"
