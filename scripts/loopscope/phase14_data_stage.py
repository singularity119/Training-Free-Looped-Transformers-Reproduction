#!/usr/bin/env python3
"""Prepare only small authorized code/config and project gold-free input to OSS.

The source pool is processed by script; no row contents or token arrays are logged.
This helper never submits a job. Generated bundle files are build artifacts.
"""
import argparse
import configparser
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

REPO = Path(__file__).resolve().parents[2]
FILES = ["src/tflt/loopscope/phase14_data.py", "scripts/loopscope/phase14_data.py",
         "scripts/loopscope/phase14_data_verify.py", "scripts/loopscope/phase14_data_start.py",
         "tests/test_phase14_data.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip()
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=REPO, text=True).strip()
    if branch != "loopscope" or top != str(REPO):
        raise ValueError("CHECKOUT_IDENTITY_MISMATCH")
    bundle = REPO / ".planning/phase14/gate_a" / config["run_id"]
    bundle.mkdir(parents=True, exist_ok=False)
    package = bundle / "package"
    package.mkdir()
    for relative in FILES:
        dest = package / "code" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, dest)
    shutil.copyfile(REPO / "scripts/loopscope/phase14_data_start.py", package / "start.py")
    (package / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    (package / "mount_probe.json").write_text(json.dumps({"run_id": config["run_id"], "oss_root": config["code_oss_root"]}))
    source_pool = Path("/Users/singularity/Desktop/tflt_digai/资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json")
    # Read only the existing gold-free artifact, then project the three allowed fields.
    with source_pool.open() as stream:
        pool = json.load(stream)
    projected = [{key: row[key] for key in ("identity", "question", "choices")} for row in pool["rows"]]
    spec = importlib.util.spec_from_file_location("phase14_core", REPO / FILES[0])
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    _, aggregate = core.validate_gpqa_pool(projected)
    (bundle / "gpqa_projection_summary.json").write_text(json.dumps(aggregate, indent=2))
    # The projected input goes directly to OSS through stdin; no new local data copy.
    mount = "/jindofs_temp/users/557030/tflt/phase14/gate_a/" + config["run_id"]
    description = config.get("task_description", "为LoopScope第14阶段准备MegaScience固定版本显式理化生共用SFT候选；CPU纯脚本完成Main448机械排重、长度与共同split/约32M候选统计，远端保留完整数据并独立回读，不训练。")
    submission = {"emp_id": "557030", "demand_id": "10923",
        "code_url": "git@gitlab.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git hxt",
        "training_image_path": "reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0",
        "gpu_type": config.get("cpu_sku", "CPU-8"), "train_node_num": 1, "train_node_shared_mem": 8,
        "train_node_disk_size": 32, "framework": "pytorch", "region": "zhangbei",
        "training_inputs": '["/jindofs_temp:jindo:jindo-lake3:/other_sample"]',
        "job_name": config.get("job_name", "expr_ms_na_v1_d_20261104212500"), "model_task_desc": description,
        "entry_file": mount + "/start.py", "training_start_params": " --config " + mount + "/config.json"}
    (bundle / "submission.json").write_text(json.dumps(submission, ensure_ascii=False, indent=2))
    provenance = {"branch": branch, "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "dirty": subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True),
        "files": FILES, "description": description, "cpu_request": {"sku": submission["gpu_type"], "nodes": 1, "gpu": 0},
        "prior_route": "page4989973/job4421534; current service acceptance and startup allocation will be checked",
        "tokenizer_metadata_verified_from": "https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507"}
    (bundle / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    if args.upload:
        base = ["/Users/singularity/.local/bin/ossutil"]
        options = ["--endpoint", "oss-cn-zhangjiakou.aliyuncs.com", "--retry-times", "1"]
        for file in sorted(package.rglob("*")):
            if file.is_file():
                result = subprocess.run(base + ["cp", str(file), config["code_oss_root"] + "/" + str(file.relative_to(package))] + options,
                                        capture_output=True, timeout=120)
                if result.returncode:
                    raise ValueError("CODE_UPLOAD_FAILED")
        # The CLI requires seekable input. Use its existing credential source in
        # memory through the official SDK; never print or persist credentials.
        import oss2
        credentials = configparser.ConfigParser()
        credentials.read(Path.home() / ".ossutilconfig")
        profile = credentials["default"]
        auth = oss2.Auth(profile["accesskeyid"], profile["accesskeysecret"])
        bucket = oss2.Bucket(auth, "https://oss-cn-zhangjiakou.aliyuncs.com", "sampool-bucket", connect_timeout=30)
        key = config["code_oss_root"].removeprefix("oss://sampool-bucket/") + "/gpqa_projected.json"
        bucket.put_object(key, json.dumps(projected, ensure_ascii=False).encode(),
                          headers={"x-oss-forbid-overwrite": "true"})
        if config.get("stage_small_hf_metadata", False):
            # Only small tokenizer/config files and whitelisted repository
            # metadata transit host memory; the full dataset never does.
            prefix = config["code_oss_root"].removeprefix("oss://sampool-bucket/")
            staged = []
            for filename in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json"):
                url = "https://huggingface.co/" + config["tokenizer_repo"] + "/resolve/" + config["tokenizer_revision"] + "/" + filename
                with urllib.request.urlopen(url, timeout=60) as response:
                    payload = response.read()
                bucket.put_object(prefix + "/tokenizer/" + filename, payload,
                                  headers={"x-oss-forbid-overwrite": "true"})
                staged.append({"file": filename, "bytes": len(payload), "source_endpoint": "https://huggingface.co"})
            url = "https://huggingface.co/api/datasets/" + config["source_repo"] + "/revision/" + config["source_revision"]
            with urllib.request.urlopen(url, timeout=30) as response:
                metadata = json.load(response)
            if metadata["sha"] != config["source_revision"] or not any(
                    row.get("rfilename") == config["source_file"] for row in metadata.get("siblings", [])):
                raise ValueError("STAGED_SOURCE_REVISION_MISMATCH")
            projected_metadata = {"id": metadata["id"], "sha": metadata["sha"],
                "cardData": {key: metadata.get("cardData", {}).get(key) for key in ("license", "license_name")},
                "fixed_file_present": True, "source_endpoint": "https://huggingface.co"}
            bucket.put_object(prefix + "/source_metadata.json", json.dumps(projected_metadata).encode(),
                              headers={"x-oss-forbid-overwrite": "true"})
            (bundle / "small_metadata_staging.json").write_text(json.dumps({
                "tokenizer_repo": config["tokenizer_repo"], "tokenizer_revision": config["tokenizer_revision"],
                "tokenizer_files": staged, "dataset_metadata": projected_metadata,
                "local_dataset_downloaded": False, "local_files_saved": False}, indent=2))
        (bundle / "upload.json").write_text(json.dumps({"uploaded_files": len([p for p in package.rglob('*') if p.is_file()]) + 1,
            "gpqa_rows": aggregate["rows"], "oss_root": config["code_oss_root"]}, indent=2))
    print(json.dumps({"bundle": str(bundle), "gpqa_summary": aggregate, "uploaded": args.upload}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"stage": "stage", "error_type": type(exc).__name__}), file=sys.stderr)
        sys.exit(1)
