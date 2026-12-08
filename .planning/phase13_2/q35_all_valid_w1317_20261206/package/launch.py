"""Fixed 5 workers per L20Z, one eight-GPU Nebula node."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent

def main():
    import torch
    c = json.loads((ROOT / "run.json").read_bytes())
    assert (c["gpus"], c["workers_per_gpu"], c["batch_size"]) == (8, 5, 2)
    assert int(os.getenv("RANK", 0)) == 0 and int(os.getenv("WORLD_SIZE", 1)) == 1
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    assert len(set(devices)) == len(devices) == torch.cuda.device_count() == 8
    names = [torch.cuda.get_device_name(i) for i in range(8)]
    assert all("L20Z" in name.upper() for name in names)
    attempt = Path(c["output"]) / "attempts" / uuid.uuid4().hex
    attempt.mkdir(parents=True)
    (attempt/"allocation.json").write_text(json.dumps(dict(devices=names, workers=40, batch_size=2)))
    workers = []
    with tempfile.TemporaryDirectory() as slots:
        try:
            for rank in range(40):
                diag = attempt / f"worker-{rank:02d}"
                diag.mkdir()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank % 8], Q35_LOAD_SLOTS=slots,
                           PYTHONPATH=os.pathsep.join((str(ROOT/"src"), os.getenv("PYTHONPATH", ""))),
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
                with (diag/"run.log").open("w") as log:
                    workers.append(subprocess.Popen([sys.executable,str(ROOT/"worker.py"),str(rank),str(diag)],
                        env=env,stdout=log,stderr=subprocess.STDOUT))
            while True:
                codes = [w.poll() for w in workers]
                if any(code not in (None,0) for code in codes):
                    raise RuntimeError(f"worker failures: {codes}")
                if all(code == 0 for code in codes):
                    break
                time.sleep(2)
        finally:
            for w in workers:
                if w.poll() is None:
                    w.terminate()
            for w in workers:
                w.wait()
    (attempt/"complete.json").write_text(json.dumps(dict(groups=5, rows=10715)))

if __name__ == "__main__":
    main()
