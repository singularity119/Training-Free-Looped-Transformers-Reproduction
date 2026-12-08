"""Observe a single receipted attempt and surface only actionable status changes."""
import argparse
import concurrent.futures
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def marker(uri):
    p = subprocess.run(["/Users/singularity/.local/bin/ossutil","cat",uri,"--quiet",
                        "--endpoint","oss-cn-zhangjiakou.aliyuncs.com","--retry-times","0",
                        "--connect-timeout","5","--read-timeout","15"], capture_output=True,timeout=25)
    if not p.returncode:
        return json.loads(p.stdout)
    if b"NoSuchKey" in p.stdout+p.stderr:
        return None
    raise RuntimeError("OSS marker query failed")


def observe(run):
    receipt = json.loads((run / "receipt.json").read_text())
    root = json.loads((run / "deployment.json").read_text())["oss_root"] + "/output"
    cfg = json.loads((run / "package/config.json").read_text())
    nodes = 1 if cfg["mode"] == "smoke" else 2
    request = urllib.request.Request(receipt["trainingJobInfoUrl"],data=b"")
    with urllib.request.urlopen(request,timeout=20) as response:
        data = json.load(response)["data"]
    if (data["modelTrainingJobId"],data["modelTaskName"]) != (receipt["modelTrainingJobId"],receipt["modelTaskName"]):
        raise ValueError("receipt mismatch")
    status = data["jobStatus"].upper()
    state = {k:data.get(k) for k in ("modelTrainingJobId","modelTaskName","jobStatus","fissionJobId",
                                       "trainingStartTime","trainingEndTime")}
    state["observed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    state["readback_ready"] = False
    if status not in ("NEW","PENDING","WAITING","QUEUEING","QUEUING"):
        names = [f"node-{i}/{n}.json" for i in range(nodes)
                 for n in ("startup","complete","failure")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            records = dict(zip(names,pool.map(marker,[root+"/"+k for k in names])))
        state["node_markers"] = {k:v for k,v in records.items() if v is not None}
        state["readback_ready"] = all(records[f"node-{n}/complete.json"] for n in range(nodes))
    terminal = status in ("COMPLETED","FINISHED","SUCCESS","SUCCEEDED","FAILED","FAIL","STOPPED","CANCELED","CANCELLED")
    failure = any("failure" in key for key in state.get("node_markers",{}))
    return state, terminal or failure


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--interval",type=int,default=40)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    errors=0
    with (args.run/"monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous = None
        while True:
            try:
                state,finished=observe(args.run)
                errors=0
                tmp=args.run/"monitor.tmp"
                tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2))
                tmp.replace(args.run/"monitor.json")
                stamp = state["jobStatus"], tuple(state.get("node_markers",{}))
                if previous!=stamp:
                    print(stamp,flush=True)
                previous=stamp
                if finished or args.once:
                    return
            except Exception as exc:
                errors+=1
                if errors>=3 or args.once:
                    raise RuntimeError(f"{errors} failed observations") from exc
            time.sleep(args.interval)


if __name__=="__main__":
    main()
