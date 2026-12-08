"""Close formal raw coverage once its existing scheduler observer reports success."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
SUCCESS = {"COMPLETED", "FINISHED", "SUCCEEDED", "SUCCESS"}
FAILURE = {"FAILED", "FAIL", "STOPPED", "CANCELED", "CANCELLED"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    with (run/"final_readback.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            snapshot = json.loads((run/"monitor.json").read_text())
            status = snapshot["jobStatus"].upper()
            if status in FAILURE or any("failure" in x for x in snapshot.get("node_markers", {})):
                print("Attempt requires executor diagnosis before combining outputs.", flush=True)
                return
            if status in SUCCESS:
                break
            time.sleep(30)
        if (run/"final_readback.json").exists():
            return
        print("Fetching sealed formal outputs for key-by-key readback.", flush=True)
        child = subprocess.run([sys.executable, str(BASE/"code/readback.py"), str(run)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(child.stdout, flush=True)
        candidates = sorted(run.glob("readback_*/verified/verification.json"))
        result = dict(job=snapshot["modelTrainingJobId"], readback_exit=child.returncode,
                      verified=False, scheduler=status)
        if candidates:
            path = candidates[-1]
            evidence = json.loads(path.read_text())
            result.update(verified=bool(child.returncode == 0 and evidence["complete"]),
                          expected=evidence["expected"], unique_valid=evidence["unique_valid"],
                          missing=evidence["missing_count"], verification=str(path))
            if result["verified"]:
                result["canonical_index"] = str(path.with_name("canonical_index.jsonl"))
        tmp = run/"final_readback.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        tmp.replace(run/"final_readback.json")
        if not result["verified"]:
            raise SystemExit("Readback needs executor review")


if __name__ == "__main__":
    main()
