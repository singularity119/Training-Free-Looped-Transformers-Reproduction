"""Fetch closed JSON artifacts and run the independent key/token/lifecycle verifier."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parents[1]
PYTHON = BASE.parents[3] / "资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python"
ENDPOINT = "oss-cn-zhangjiakou.aliyuncs.com"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--previous-output", type=Path, action="append", default=[])
    args = p.parse_args()
    run = args.run.resolve()
    dep = json.loads((run/"deployment.json").read_text())
    cfg = json.loads((run/"package/config.json").read_text())
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    location = run / ("readback_" + now)
    output = location / "output"
    output.mkdir(parents=True)
    subprocess.run(["/Users/singularity/.local/bin/ossutil","cp","-r",dep["oss_root"]+"/output/",
                    str(output)+"/","--include","*.json","--endpoint",ENDPOINT,"--quiet"],
                   stdout=subprocess.DEVNULL, check=True)
    verify = location / "verified"
    subprocess.run([str(PYTHON),str(BASE/"code/verify_readback.py"),"--mode",cfg["mode"],
                    "--output",str(verify), *map(str,args.previous_output),str(output)],check=True)
    print(verify/"verification.json")


if __name__=="__main__":
    main()
