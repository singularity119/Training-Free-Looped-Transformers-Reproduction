"""Use completed smoke measurements to prepare a byte-matched 16-A100 package."""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("smoke", type=Path)
    p.add_argument("proof", type=Path)
    args = p.parse_args()
    status = json.loads((args.smoke/"monitor.json").read_text())
    if status["jobStatus"].upper() not in {"COMPLETED","FINISHED","SUCCESS","SUCCEEDED"}:
        raise ValueError("smoke allocation must finish before submitting 16 formal GPUs")
    output = args.proof.parent.parent/"output"
    env = json.loads((output/"worker-0/environment.json").read_text())
    records = [json.loads(path.read_text()) for path in sorted((output/"worker-0/records").glob("*.json"))]
    if not ("A100" in env["gpu"] and env["runtime_profile"] == "cu121" and len(records)==8):
        raise ValueError("smoke runtime or device evidence differs")
    peak = max(r["peak_reserved_bytes"] for r in records)
    # BF16 KV: 36 layers, 8 KV heads, 128 wide, K+V, two bytes.
    extra_kv = 8192*36*8*128*2*2
    high = json.loads((BASE.parent/"mmlupro10_20261110/formal1_20261110024825/verification.json").read_text())
    reserve = max(peak+extra_kv, high["max_peak_reserved_bytes"]) + 1024**3
    packing = min(6, int(.92*env["total_memory_bytes"]//reserve))
    if packing < 1:
        raise ValueError("no safe packing fits")
    new = subprocess.check_output([sys.executable,str(BASE/"code/package_run.py"),"formal","--packing",
                                   str(packing),"--verification",str(args.proof)], text=True)
    run=Path(new.strip())
    original=args.smoke/"package"
    for f in original.rglob("*"):
        if f.is_file() and f.name!="config.json" and "__pycache__" not in f.parts:
            if not filecmp.cmp(f,run/"package"/f.relative_to(original),shallow=False):
                raise ValueError("packaged source/input differs from smoke: "+str(f.relative_to(original)))
    evidence=dict(device=env["gpu"],device_bytes=env["total_memory_bytes"],
                  measured_smoke_peak_reserved=peak,extra_8192_kv_bytes=extra_kv,
                  historical_full_max_reserved=high["max_peak_reserved_bytes"],headroom_per_worker=1024**3,
                  packing=packing,total_workers=16*packing,estimated_reserved_and_headroom=packing*reserve,
                  same_gpu_throughput_measured_in_this_smoke=False,
                  source_and_inputs_matched_smoke=True)
    (run/"packing.json").write_text(json.dumps(evidence,indent=2))
    print(run)


if __name__=="__main__":
    main()
