#!/usr/bin/env python3
"""Export committed Phase12 smoke source and explicit no-quota submission JSON."""
import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def build(output, attempt, job_name):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])
    branch = git("branch", "--show-current").decode().strip()
    commit = git("rev-parse", "HEAD").decode().strip()
    if branch != "loopscope" or Path(git("rev-parse", "--show-toplevel").decode().strip()) != ROOT:
        raise ValueError("dedicated loopscope checkout required")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                    "71ba4b519efe7eac119f5fc71bcc9003fb674a05", commit], check=True)
    if not attempt.replace("_", "").isalnum() or not 8 <= len(job_name) <= 32:
        raise ValueError("invalid fresh attempt or platform job name")
    paths = ["src/tflt", "scripts/loopscope", "configs/loopscope/phase11_panel.json",
             "configs/loopscope/phase12_lingjing.json"]
    if git("diff", "--name-only", "HEAD", "--", *paths).strip():
        raise ValueError("runtime code must be committed before export")
    output.mkdir(parents=True, exist_ok=False)
    cloud = Path("/jindofs_temp/users/557030/tflt/phase12/gate_b") / attempt
    oss = "oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_b/" + attempt + "/"
    info = {"source_branch": branch, "source_commit": commit, "source_root": str(ROOT),
            "gate": "B", "contains_model_or_data": False, "target_gold_loaded": False}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit, "--", *paths))) as source:
        with tarfile.open(output / "runtime.tar.gz", "w:gz") as target:
            for member in source.getmembers():
                target.addfile(member, source.extractfile(member) if member.isfile() else None)
            data = json.dumps(info).encode()
            entry = tarfile.TarInfo("bundle-info.json")
            entry.size = len(data)
            target.addfile(entry, io.BytesIO(data))
    config = json.loads(git("show", commit + ":configs/loopscope/phase12_lingjing.json"))
    config.update(source_commit=commit, synthetic=True, cloud_root=str(cloud), oss_root=oss)
    submission = dict(config["submission_base"], job_name=job_name, entry_file=str(cloud / "start.py"),
                      training_start_params=" " + shlex.join(["--root", str(cloud), "--timeout-seconds", "1740"]))
    if "quota_project" in submission or submission["train_node_num"] != 1 or submission["gpu_type"] != "H20":
        raise ValueError("Gate B resource boundary differs")
    for name, data in (("experiment.json", config), ("submission.json", submission), ("bundle-info.json", info)):
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (output / "start.py").write_bytes(git("show", commit + ":scripts/loopscope/phase12_start.py"))
    print(json.dumps({"status": "SMOKE_BUNDLE_READY", "source_commit": commit, "output": str(output),
                      "cloud_root": str(cloud), "oss_root": oss, "quota_project_omitted": True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--job-name", required=True)
    args = parser.parse_args()
    build(args.output_dir, args.attempt, args.job_name)
