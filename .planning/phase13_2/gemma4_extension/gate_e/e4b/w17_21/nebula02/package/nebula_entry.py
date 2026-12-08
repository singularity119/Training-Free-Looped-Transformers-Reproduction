"""Start the frozen evaluation from a node-local Python and Torch environment."""
import os
from pathlib import Path
import shutil
import hashlib
import subprocess
import tempfile

ROOT = Path("/data/oss_bucket_0/deltalake/other_sample/users/557030/tflt")
RUNTIME = ROOT / "g4e17_neb01"
OUTPUT = ROOT / "g4er/e4b/w17_21/nebula02"

def main():
    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["RANK"]) not in (0, 1):
        raise ValueError("expected two MDL node processes")
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    prefix = Path(tempfile.mkdtemp(prefix="gemma_neb_")) / "env"
    source = ROOT / "g4e17_neb02_boot/micromamba"
    conda = str(prefix.parent / "micromamba")
    shutil.copyfile(source, conda)
    if hashlib.sha256(Path(conda).read_bytes()).hexdigest() != "701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd":
        raise RuntimeError("bootstrap binary digest mismatch")
    os.chmod(conda, 0o700)
    env["MAMBA_ROOT_PREFIX"] = str(prefix.parent / "mamba")
    env["CONDA_SUBDIR"] = "linux-64"
    subprocess.run([conda, "--no-rc", "create", "-y", "-p", str(prefix), "--override-channels",
                    "-c", "https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main", "python=3.12", "pip"], check=True, env=env)
    python = str(prefix / "bin/python")
    subprocess.run([python, "-m", "pip", "install", "--no-cache-dir", "--index-url",
                    "https://mirrors.aliyun.com/pypi/simple/", "torch==2.10.0"], check=True, env=env)
    subprocess.run([python, "-c", "import torch; assert torch.version.cuda == '12.8' and torch.cuda.device_count() == 8, (torch.version.cuda, torch.cuda.device_count())"], check=True, env=env)
    os.execve(python, [python, str(RUNTIME / "entry.py"), "--checkpoint",
                       str(ROOT / "frozen_ckpts/google/gemma-4-E4B-it"),
                       "--attempt-dir", str(OUTPUT)], env)

if __name__ == "__main__":
    main()
