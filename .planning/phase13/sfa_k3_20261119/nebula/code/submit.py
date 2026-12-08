"""Submit one named Nebula SFA inference job and retain the platform receipt."""
import argparse
import configparser
import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess


PROJECT = "SecureAGI"
QUEUE = "secureagi_common_l20z_cn1040"
CLI = Path(shutil.which("nebula-cli")).resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    scope = "resume" if run.name.startswith("resume_") else "infer"
    job = f"expr_sfak3_qwen4b_p13_{scope}_" + run.name.rsplit("_", 1)[1]
    cluster = json.loads((run/"package/cluster.json").read_text())
    if cluster["worker"]["gpu"] != 800:
        raise ValueError("expected eight GPUs on each Nebula node")
    config = dict(nebula_project=PROJECT, odps_project="sec_large_dev", user_id="557030",
                  queue=QUEUE, worker_count=2, algo_name="pytorch260", entry="nebula_entry.py",
                  job_name=job, oss_bucket="sampool-bucket", oss_endpoint="cn-zhangjiakou.oss.aliyuncs.com",
                  requirements_file_name="requirements.txt", max_failover_times=0,
                  public_pool_job_type="queuing", **{"file.cluster_file":"cluster.json"})
    print(json.dumps(config), flush=True)
    if not args.submit:
        return
    lookup = subprocess.run([str(CLI),"task","list","--nebula_project",PROJECT,"--job_name",job,
                             "--output","json","--silent"],capture_output=True,text=True,timeout=45)
    if lookup.returncode or not ("No tasks found" in lookup.stdout or lookup.stdout.strip()=="[]"):
        raise RuntimeError("Identically named task or inconclusive platform lookup")
    if (run/"receipt.json").exists():
        raise RuntimeError("run already has a receipt")
    secrets = configparser.RawConfigParser()
    secrets.read(Path.home()/".ossutilconfig")
    auth = secrets["default"]
    launch = ["run","mdl",*[f"--{k}={v}" for k,v in config.items()]]
    for flag, key in (("access_id","accesskeyid"),("access_key","accesskeysecret"),
                      ("oss_access_id","accesskeyid"),("oss_access_key","accesskeysecret")):
        launch.append(f"--{flag}={auth[key]}")
    (run/"submission.json").write_text(json.dumps(config,indent=2))
    with (run/"submission_started.json").open("x") as stream:
        json.dump(dict(job_name=job, utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),stream)
    # Feed arguments privately to the unchanged CLI entry point in its own process.
    wrapper = ("const fs=require('node:fs'); const cli=process.argv[1]; "
               "process.argv=[process.execPath,cli,...JSON.parse(fs.readFileSync(0,'utf8'))];require(cli);")
    proc = subprocess.run([shutil.which("node"),"-e",wrapper,str(CLI)],cwd=run/"package",
                          input=json.dumps(launch),text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,timeout=600)
    ids = re.findall(r"(?:task_id=|Instance started:\s+)([0-9a-f]{32})",proc.stdout)
    evidence = dict(exit_code=proc.returncode, task_ids=sorted(set(ids)))
    (run/"client_exit.json").write_text(json.dumps(evidence,indent=2))
    if not ids or len(set(ids)) != 1:
        safe=proc.stdout
        for key in ("accesskeyid","accesskeysecret"):
            safe=safe.replace(auth[key],"[redacted]")
        errors=[re.sub(r"https?://\S+","[url]",line)[:400] for line in safe.splitlines()
                if re.search(r"(denied|failed|error|invalid)",line,re.I) and
                not re.search(r"(token|access.?key|credential|signature|authorization)",line,re.I)]
        print(json.dumps(dict(evidence, errors=errors[-4:])))
        raise SystemExit("Receipt not confirmed. Check exact name before any retry.")
    receipt=dict(task_id=ids[-1],job_name=job,project=PROJECT,queue=QUEUE,total_gpu=16,
                 logview="https://nebula2.alibaba-inc.com/log/logview/xdl/view?task_id="+ids[-1])
    with (run/"receipt.json").open("x") as stream:
        json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
