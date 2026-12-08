"""Launch four independent batch-one SFA processes per PPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import uuid

BUNDLE_SHA = '1818f8445bf562414bc50384cb734bc8c3cb3f51c61bc0119666820558cc9070'

def main(bundle):
    import torch
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    visible = torch.cuda.device_count()
    if world not in (1, 8) or not 0 <= rank < world:
        raise RuntimeError(f"Unexpected single-node launcher topology {rank}/{world}")
    if visible == 8:
        if rank:
            return
        gpus = list(range(8))
    elif world == 8 and visible == 1:
        gpus = [rank]
    else:
        raise RuntimeError(f"Unexpected PPU allocation rank={rank} world={world} visible={visible}")
    output = bundle.parent / "output"
    attempt = output / "bootstrap" / f"rank-{rank}-{uuid.uuid4().hex}"
    attempt.mkdir(parents=True)
    try:
        names = [torch.cuda.get_device_name(i) for i in range(visible)]
        (attempt / "startup.json").write_text(json.dumps(dict(rank=rank, world=world, devices=names,
            torch=torch.__version__, cuda=torch.version.cuda)))
        with tempfile.TemporaryDirectory(prefix="sfa_ppu_") as directory:
            root = Path(directory)
            if hashlib.sha256(bundle.read_bytes()).hexdigest() != BUNDLE_SHA:
                raise RuntimeError("Bundle checksum mismatch")
            with tarfile.open(bundle) as archive:
                archive.extractall(root, filter="data")
            deps = root / "deps"
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile",
                            "--only-binary=:all:", "--target", str(deps), "-r", str(root/"requirements.txt")],
                           check=True)
            env = dict(os.environ, PYTHONPATH=str(deps)+os.pathsep+str(root/"src"),
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
            env = {k:v for k,v in env.items() if k not in ("RANK","WORLD_SIZE","LOCAL_RANK","LOCAL_WORLD_SIZE",
                "MASTER_ADDR","MASTER_PORT","GROUP_RANK","ROLE_RANK","ROLE_WORLD_SIZE")
                and not k.startswith(("TORCHELASTIC_","OMPI_","PMI_","PMIX_"))}
            devices = os.environ.get("CUDA_VISIBLE_DEVICES")
            ids = devices.split(",") if devices else list(map(str, range(visible)))
            if len(ids) != visible:
                raise RuntimeError("CUDA visibility and device count disagree")
            children = []
            try:
                for gpu in gpus:
                    device = ids[gpu] if visible == 8 else ids[0]
                    for slot in range(4):
                        worker = gpu + slot * 8
                        children.append(subprocess.Popen([sys.executable, str(root/"entry.py"), str(worker)],
                            cwd=root, env=dict(env, CUDA_VISIBLE_DEVICES=device)))
                while any(child.poll() is None for child in children):
                    if any(child.returncode not in (0,None) for child in children):
                        raise RuntimeError("PPU inference worker failed; see worker traceback")
                    time.sleep(2)
                if any(child.returncode for child in children):
                    raise RuntimeError("PPU inference worker failed at exit")
            finally:
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                for child in children:
                    child.wait()
        (attempt/"complete.json").write_text(json.dumps(dict(workers=len(children))))
    except BaseException:
        (attempt/"failure.json").write_text(json.dumps(dict(traceback=traceback.format_exc())))
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    main(parser.parse_args().bundle)
