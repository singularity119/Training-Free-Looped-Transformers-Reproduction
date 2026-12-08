"""Read back all Nebula restart generations with the retained predecessor output."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

from check_nebula import probe

ROUND = Path(__file__).resolve().parents[2]
PYTHON = ROUND.parents[3] / "资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    dep = json.loads((run/"deployment.json").read_text())
    root = dep["oss_root"]
    generations = ["output"]
    for node in range(2):
        ptr = probe(f"{root}/output/node-{node}/active_generation.json")
        if ptr:
            if ptr["node"] != node:
                raise ValueError("generation pointer node mismatch")
            generations.extend(f"output-g{g}-node{node}" for g in range(1,ptr["generation"]+1))
    tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    readback = run / ("readback_" + tag)
    readback.mkdir()
    paths = []
    previous = dep.get("missing_keys_source")
    if previous:
        parent = Path(previous).resolve().parent.parent
        manifest = parent/"readback_roots.json"
        paths.extend(json.loads(manifest.read_text()) if manifest.exists() else [str(parent/"output")])
    for name in generations:
        dest = readback/name
        dest.mkdir()
        subprocess.run(["ossutil","cp","-r",f"{root}/{name}/",str(dest)+"/","--quiet",
                        "--include","*.json","--endpoint","oss-cn-zhangjiakou.aliyuncs.com"],
                       stdout=subprocess.DEVNULL,check=True)
        paths.append(str(dest))
    (readback/"readback_roots.json").write_text(json.dumps(paths,indent=2))
    subprocess.run([str(PYTHON),str(ROUND/"code/verify_readback.py"),"--mode","formal","--output",
                    str(readback/"verified"),*paths],check=True)


if __name__=="__main__":
    main()
