import json
import os
import sys
import uuid
from pathlib import Path

root = Path("/data/oss_bucket_0/deltalake/other_sample/users/557030/tflt")
runtime = root / "g4e17_neb03"
sys.path.insert(0, str(runtime / "scripts/loopscope/gemma4_extension"))
from acquisition_entry import Supervisor, gpu_devices, worker_environment

def main():
    import torch
    rank = int(os.environ["RANK"])
    assert rank in (0, 1) and int(os.environ["WORLD_SIZE"]) == 2
    assert torch.__version__.split("+")[0] == "2.6.0" and torch.version.cuda == "12.8"
    devices = gpu_devices(os.environ, torch.cuda.device_count())
    previous = root / "g4er/e4b/w17_21/nebula03"
    admission = json.loads((previous / "node-0/formal_admission.json").read_text())
    packing = admission["packing"]
    count = admission["workers"]
    assert admission["status"] == "ADMITTED" and count == 16 * packing
    node = root / f"g4er/e4b/w17_21/nebula04/node-{rank}"
    node.mkdir(exist_ok=True, parents=True)
    prior_runs = sorted(node.glob("run-*"))
    run = node / ("run-" + uuid.uuid4().hex)
    run.mkdir()
    supervisor = Supervisor(run, None)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None,(str(runtime / "src"),os.getenv("PYTHONPATH")))),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    workers = []
    try:
        for local, device in enumerate(devices):
            for slot in range(packing):
                index = (rank * 8 + local) * packing + slot
                name = f"worker_{index}"
                cmd = [sys.executable, str(runtime / "scripts/loopscope/gemma4_extension/evaluation_worker.py"),
                       "--checkpoint", str(root / "frozen_ckpts/google/gemma-4-E4B-it"),
                       "--manifest", str(runtime / "inputs/manifest.json"), "--inputs", str(runtime / "inputs/formal.jsonl"),
                       "--window-start","17","--mode","full","--output-dir",str(run/name),"--worker-index",str(index),
                       "--worker-count",str(count),"--gpu-model","L20Z"]
                for prior in [previous/"node-0/admission",previous/f"node-{rank}"/name,*[p/name for p in prior_runs]]:
                    cmd.extend(["--prior-root",str(prior)])
                workers.append(supervisor.launch(name,cmd,worker_environment(env,device,16,rank)))
        supervisor.wait_all(workers)
    finally:
        supervisor.close()

if __name__ == "__main__":
    main()
