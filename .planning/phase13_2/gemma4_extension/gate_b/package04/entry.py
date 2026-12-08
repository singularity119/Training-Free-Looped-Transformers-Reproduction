"""Run an isolated Gemma B worker under the submission deadline."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--attempt-dir",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--deadline-unix",type=float,required=True)
    args=parser.parse_args()
    args.attempt_dir.mkdir(exist_ok=False,parents=True)
    root=Path(__file__).resolve().parent
    env=dict(os.environ)
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="gemma4b_") as deps, (args.attempt_dir/"process.log").open("x") as log:
        env["PYTHONPATH"]=os.pathsep.join([deps,str(root/"src")])
        staged = Path(deps) / args.checkpoint.name
        commands=[
          ([sys.executable,"-m","pip","--isolated","install","--no-deps","--only-binary=:all:","--no-compile","--target",deps,"--index-url","https://mirrors.aliyun.com/pypi/simple/","-r",str(root/"requirements.txt")],180),
          ([sys.executable,str(root/"stage_checkpoint.py"),str(args.checkpoint),str(staged),str(args.deadline_unix-5)],1440),
          ([sys.executable,str(root/"preflight.py"),"--checkpoint",str(staged),"--representatives",str(root/(args.checkpoint.name+".json")),"--attempt-dir",str(args.attempt_dir)],1440)]
        for command,cap in commands:
            budget=min(cap,args.deadline_unix-time.time()-5)
            if budget<=0: raise TimeoutError("submission deadline expired")
            child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try: code=child.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                print("child exceeded deadline", command[1], time.time(), file=log, flush=True)
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                raise
            if code: return code
    return 0


if __name__=="__main__":
    raise SystemExit(main())
