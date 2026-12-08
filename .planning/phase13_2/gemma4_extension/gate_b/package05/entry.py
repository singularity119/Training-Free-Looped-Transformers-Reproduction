"""Run an isolated Gemma B worker."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--attempt-dir",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    args=parser.parse_args()
    args.attempt_dir.mkdir(exist_ok=False,parents=True)
    root=Path(__file__).resolve().parent
    env=dict(os.environ)
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="gemma4b_") as deps, (args.attempt_dir/"process.log").open("x") as log:
        env["PYTHONPATH"]=os.pathsep.join([deps,str(root/"src")])
        staged = Path(deps) / args.checkpoint.name
        commands=[
          [sys.executable,"-m","pip","--isolated","install","--no-deps","--only-binary=:all:","--no-compile","--target",deps,"--index-url","https://mirrors.aliyun.com/pypi/simple/","-r",str(root/"requirements.txt")],
          [sys.executable,str(root/"stage_checkpoint.py"),str(args.checkpoint),str(staged)],
          [sys.executable,str(root/"preflight.py"),"--checkpoint",str(staged),"--representatives",str(root/(args.checkpoint.name+".json")),"--attempt-dir",str(args.attempt_dir)]]
        for command in commands:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
