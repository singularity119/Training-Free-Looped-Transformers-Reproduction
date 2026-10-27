#!/usr/bin/env python3
"""Export committed Phase12 formal source and explicit A10016 submission JSON."""
import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def build(output, attempt, job_name, resume_root=None, missing_file=None, packing=1, successful_count=None):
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
             "configs/loopscope/phase12_formal_a100.json"]
    if git("diff", "--name-only", "HEAD", "--", *paths).strip():
        raise ValueError("runtime code must be committed before export")
    output.mkdir(parents=True, exist_ok=False)
    cloud = Path("/jindofs_temp/users/557030/tflt/phase12/gate_c") / attempt
    oss = "oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/" + attempt + "/"
    info = {"source_branch": branch, "source_commit": commit, "source_root": str(ROOT),
            "gate": "C", "contains_model_or_data": False, "target_gold_loaded": False}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit, "--", *paths))) as source:
        with tarfile.open(output / "runtime.tar.gz", "w:gz") as target:
            for member in source.getmembers():
                target.addfile(member, source.extractfile(member) if member.isfile() else None)
            data = json.dumps(info).encode()
            entry = tarfile.TarInfo("bundle-info.json")
            entry.size = len(data)
            target.addfile(entry, io.BytesIO(data))
    config = json.loads(git("show", commit + ":configs/loopscope/phase12_formal_a100.json"))
    config.update(source_commit=commit, synthetic=False, cloud_root=str(cloud), oss_root=oss)
    if resume_root is not None:
        if missing_file is None or successful_count is None or packing not in (1, 2):
            raise ValueError("resume requires an explicit missing plan/count and initially at most packing2")
        missing = json.loads(Path(missing_file).read_text())
        if len(missing) + successful_count != 42915:
            raise ValueError("resume counts do not cover frozen matrix")
        (output / "missing.json").write_text(json.dumps(missing))
        config.update(packing=packing, resume={"prior_root": str(resume_root),
            "successful_count": successful_count, "missing_count": len(missing)})
    submission = dict(config["submission_base"], job_name=job_name, entry_file=str(cloud / "start.py"),
                      training_start_params=" " + shlex.join(["--root", str(cloud)]))
    if submission["quota_project"] != "a100_agi_large_16" or submission["train_node_num"] != 16 or submission["gpu_type"] != "A100-8x-640G":
        raise ValueError("Gate C resource boundary differs")
    for name, data in (("experiment.json", config), ("submission.json", submission), ("bundle-info.json", info)):
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (output / "start.py").write_bytes(git("show", commit + ":scripts/loopscope/" + ("phase12_resume_start.py" if resume_root else "phase12_formal_start.py")))
    print(json.dumps({"status": "FORMAL_BUNDLE_READY", "source_commit": commit, "output": str(output),
                      "cloud_root": str(cloud), "oss_root": oss, "quota_project": "a100_agi_large_16"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--resume-root", type=Path)
    parser.add_argument("--missing-file", type=Path)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--successful-count", type=int)
    args = parser.parse_args()
    build(args.output_dir, args.attempt, args.job_name, args.resume_root, args.missing_file,
          args.packing, args.successful_count)
