"""Launch independent batch-one workers; keep completed pairs across MDL reschedules."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from evaluation_worker import generate_pair, validate_record
from tflt.loopscope.phase13_2.evaluation_contract import read_panel

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(record, row, cell, index):
    validate_record(record, row, cell, 15, index)
    d = record["spectral"]
    expected = 1 if cell["policy"] == "fixed_t0" else 2
    if (d["fit_count"], d["decode_refits"], d["fit_error_count"], d["bank_released"],
        d["direction_estimator"], d["k"], d["m"], d["strength"], d["direction_policy"]) != (
        expected, 0, 0, True, "sfa_power", 2, cell["m"], cell["strength"], cell["policy"]):
        raise ValueError("unexpected SFA diagnostics")
    for kind, count in (("prefill", 1), ("decode", len(record["generated_ids"]) - 1)):
        for t, item in enumerate(d["calls_by_kind_and_t"][kind]):
            if (item["t"], item["callbacks"], item["uses"]) != (t, count, count if expected == 2 or t == 1 else 0):
                raise ValueError("unexpected intervention schedule")
        if len(d["calls_by_kind_and_t"][kind]) != 2:
            raise ValueError("missing intervention step")

def scan(root, assigned):
    found = {}
    for path in root.glob("attempt-*/records/*.json"):
        idx, checksum = path.stem.split("-", 1)
        index = int(idx)
        if index not in assigned:
            continue
        data = path.read_bytes()
        if digest(data) != checksum:
            continue
        cell, row = assigned[index]
        record = json.loads(data)
        verify(record, row, cell, index)
        signature = digest(json.dumps([record["input_ids"],record["generated_ids"]]).encode())
        if found.setdefault(index, signature) != signature:
            raise ValueError(f"conflicting completed pair {index}")
    return found

def worker(rank):
    from evaluation_setup import setup
    import torch
    cfg = json.loads((HERE / "run.json").read_text())
    rows = read_panel(HERE / "formal.jsonl")
    if digest((HERE / "formal.jsonl").read_bytes()) != cfg["panel_sha256"]:
        raise ValueError("panel changed")
    work = {}
    for j, cell in enumerate(cfg["cells"]):
        for i, row in enumerate(rows):
            index = j * len(rows) + i
            if index % 64 == rank:
                work[index] = (dict(cell,benchmark=row["benchmark"]), row)
    root = Path(cfg["output"]) / digest((HERE / "run.json").read_bytes()) / f"worker-{rank % 16}"
    attempt = root / ("attempt-" + uuid.uuid4().hex)
    records = attempt / "records"
    records.mkdir(parents=True)
    done = scan(root, work)
    if cfg["window"] != [15,19] or len(cfg["cells"]) != 16:
        raise ValueError("unexpected experiment configuration")
    model = None
    for stage, groups in enumerate(([0], [1], [2], [3], range(4,16))):
        members = [i for i in work if i // len(rows) in groups]
        for index in members:
            if index in done:
                continue
            if model is None:
                args = SimpleNamespace(checkpoint=cfg["checkpoint"], worker_index=rank,worker_count=64,
                    gpu_model="L20Z",kernel_policy="native",attention_backend="sdpa",output_dir=attempt)
                torch.manual_seed(cfg["model_seed"])
                model,tok,_,runtime,_ = setup(args)
            cell,row = work[index]
            result = generate_pair(model,tok,row,cell,cfg["window"][0],index,runtime)
            verify(result,row,cell,index)
            data = json.dumps(result,ensure_ascii=False,allow_nan=False).encode()
            path = records / f"{index:06d}-{digest(data)}.json"
            path.write_bytes(data)
        if stage < 4:
            # Persistent rank acknowledgements follow successful record closes.
            marker = root.parent / "pack4-barriers" / f"stage-{stage}"
            marker.mkdir(parents=True, exist_ok=True)
            (marker / str(rank)).touch()
            while not all((marker / str(r)).exists() for r in range(64)):
                time.sleep(3)
    if set(scan(root,work)) != set(work):
        raise RuntimeError("incomplete worker coverage")
    (attempt/"complete.json").write_text(json.dumps({"verified":len(work)}))

def main():
    if len(sys.argv)==3 and sys.argv[1]=="--worker":
        worker(int(sys.argv[2]))
        return
    node = int(os.environ["RANK"])
    if node not in (0,1) or int(os.environ["WORLD_SIZE"])!=2:
        raise RuntimeError("expected two nodes")
    children = []
    try:
        for gpu in range(8):
            for slot in range(4):
                rank = node * 8 + gpu + 16 * slot
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
                children.append(subprocess.Popen([sys.executable, __file__, "--worker", str(rank)], env=env))
        while any(p.poll() is None for p in children):
            if any(p.returncode not in (None,0) for p in children):
                raise RuntimeError("worker failed")
            time.sleep(2)
        if any(p.returncode for p in children):
            raise RuntimeError("worker failed")
    finally:
        for p in children:
            if p.poll() is None: p.terminate()
        for p in children: p.wait()

if __name__=="__main__":
    main()
