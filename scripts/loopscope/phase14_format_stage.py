#!/usr/bin/env python3
"""Stage only code/config for the single authorized Lingjing CPU sidecar."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip() != "loopscope":
        raise ValueError("BRANCH_MISMATCH")
    root = REPO / ".planning/phase14/gate_b" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    package = root / "package"
    files = ["scripts/loopscope/phase14_format.py", "src/tflt/loopscope/phase14_data.py",
             "scripts/loopscope/phase14_data_start.py"]
    for relative in files:
        dest = package / "code" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, dest)
    shutil.copyfile(REPO / "scripts/loopscope/phase14_format_start.py", package / "start.py")
    mount = "/jindofs_temp/users/557030/tflt/phase14/gate_b/" + args.run_id
    oss = "oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/gate_b/" + args.run_id
    config = {"run_id": args.run_id, "cpu_sku": "CPU-32", "code_oss_root": oss,
              "data_root": "/jindofs_temp/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z"}
    (package / "config.json").write_text(json.dumps(config, indent=2))
    old = json.loads((REPO / ".planning/phase14/gate_a/a5_jinja_20261104T165600Z/submission.json").read_text())
    timestamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%d%H%M%S")
    old.update(job_name="expr_ms_q4_v1_f_" + timestamp,
        model_task_desc="LoopScope第14阶段B只读CPU格式统计：复用A已验收MegaScience，汇总终答格式、生成诊断分段与固定1M监督token前缀；CPU32/24进程，不改A、不训练、不读取GPQA。",
        entry_file=mount + "/start.py", training_start_params=" --config " + mount + "/config.json")
    (root / "submission.json").write_text(json.dumps(old, ensure_ascii=False, indent=2))
    (root / "provenance.json").write_text(json.dumps({"branch": "loopscope", "files": files,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "dirty": subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True),
        "cpu":32, "memory_gib":128, "gpu":0, "platform":"LINGJING",
        "image_basis":"Same official quake image accepted and started in Gate A on 2026-11-05; current direct document fetch requires login; built-in browser timed out. Runtime resource/version evidence required."}, indent=2))
    for file in package.rglob("*"):
        if file.is_file():
            result = subprocess.run(["/Users/singularity/.local/bin/ossutil", "cp", str(file), oss + "/" + str(file.relative_to(package)),
                "--endpoint", "oss-cn-zhangjiakou.aliyuncs.com", "--retry-times", "1"], capture_output=True, timeout=120)
            if result.returncode:
                raise RuntimeError("FORMAT_CODE_UPLOAD_FAILED")
    (root / "upload.json").write_text(json.dumps({"files": sum(p.is_file() for p in package.rglob('*')), "oss_root":oss}))
    print(json.dumps({"bundle":str(root), "cpu":32,"gpu":0}))


if __name__ == "__main__":
    main()
