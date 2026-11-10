#!/usr/bin/env python3
"""Build the exact small Gate B Nebula package; no model/data local download."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[2]
FILES = ["src/tflt/loopscope/phase14_model.py", "src/tflt/loopscope/phase14_loss.py",
         "src/tflt/loopscope/phase14_train.py", "src/tflt/loopscope/phase14_microbatch.py",
         "src/tflt/loopscope/phase14_capacity.py",
         "src/tflt/loopscope/phase14_distributed.py", "src/tflt/loopscope/phase14_distributed_data.py",
         "scripts/loopscope/phase14_preflight.py", "scripts/loopscope/phase14_train_start.py",
         "scripts/loopscope/phase14_epoch_reload.py", "src/tflt/loopscope/phase14_gpu_adam.py"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scopes", nargs="+", default=["LORA"])
    parser.add_argument("--workload-config", type=Path)
    parser.add_argument("--gate", choices=["b", "c"], default="b")
    args = parser.parse_args()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip()
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=REPO, text=True).strip()
    if branch != "loopscope" or top != str(REPO):
        raise RuntimeError("CHECKOUT_IDENTITY_MISMATCH")
    subprocess.run(["git", "merge-base", "--is-ancestor", "4f59bd93eca4da3cbf458a93508f91c5b23912bc", "HEAD"], cwd=REPO, check=True)
    root = REPO / ".planning/phase14" / ("gate_" + args.gate) / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    package = root / "package"
    for relative in FILES:
        dest = package / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, dest)
    # Avoid importing the historical top-level tflt package and its dependencies.
    for relative in ("src/tflt/__init__.py", "src/tflt/loopscope/__init__.py"):
        (package / relative).write_text("")
    source = {"source": "USER_DESIGNATED_PHASE13_OSS", "revision": "UNVERIFIED_OSS_COPY",
        "oss_uri": "oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/",
        "authorization": "2026-11-05 user explicitly chooses Phase13 inference checkpoint for training; planning binding in Gate B contract",
        "read_only": True, "model_downloaded_locally": False}
    (package / "model_source.json").write_text(json.dumps(source, indent=2))
    description = "LoopScope第14阶段B星云单卡短预检：按用户指定改用Phase13只读OSS Qwen3-4B副本（revision未核），停止外网下载；核验A tokenizer兼容、K2缓存/梯度和重载，不运行正式训练或GPQA。"
    config = {"run_id": args.run_id, "oss_mount": "/data/oss_bucket_0", "gpus_per_worker": 1,
              "compute_timeout_seconds": 1800, "scopes": args.scopes, "description": description}
    if args.workload_config:
        work = json.loads(args.workload_config.read_text())
        config.update(work)
        description = config["description"]
    config["gate"] = args.gate
    (package / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    (package / "cluster.json").write_text(json.dumps({"worker": {"cpu": 1600, "gpu": 100, "memory": 128000}}, indent=2))
    (package / "requirements.txt").write_text("transformers==4.57.1\ntokenizers==0.22.1\nhuggingface-hub==0.36.0\nsafetensors==0.6.2\njinja2==3.1.6\npyarrow==19.0.1\ntqdm>=4.27,<5\n")
    timestamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%d%H%M%S")
    submission = {"nebula_project": "SecureAGI", "odps_project": "sec_large_dev", "user_id": "557030",
        "queue": "secureagi_common_l20z_cn1040", "worker_count": 1, "file.cluster_file": "cluster.json",
        "algo_name": "pytorch260", "launcher": "accelerate", "entry": "",
        "user_params": "--num_processes=1 scripts/loopscope/phase14_train_start.py --config config.json",
        "job_name": "expr_" + (config.get("job_alias") or "synth_qwen4b_v1_ce_sp_frob") + "_" + timestamp,
        "oss_bucket": "sampool-bucket", "oss_endpoint": "cn-zhangjiakou.oss.aliyuncs.com",
        "requirements_file_name": "requirements.txt", "max_failover_times": 0,
        "public_pool_job_type": "queuing"}
    (root / "submission.json").write_text(json.dumps(submission, ensure_ascii=False, indent=2))
    provenance = {"branch": branch, "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "dirty": subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True), "files": FILES,
        "description": description, "total_gpu": 1, "worker_count": 1, "gpu_per_worker": 1,
        "model_source": source, "resource_accounting": "live nonterminal requests checked again by submit helper", "platform": "NEBULA",
        "elastic_queue_requested": True, "description_platform_field": "not_verified_manifest_only"}
    (root / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    if config.get("mode") == "distributed":
        config["gpus_per_worker"] = 8
        (package / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
        (package / "cluster.json").write_text(json.dumps({"worker": {"cpu": 18400, "gpu": 800, "memory": 1920000}}, indent=2))
        submission.pop("launcher")
        # MDL defaults to a Python entry; a .sh path is still parsed as Python.
        submission.update(entry="scripts/loopscope/phase14_train_start.py",
                          user_params="--config config.json", worker_count=2)
        (root / "submission.json").write_text(json.dumps(submission, ensure_ascii=False, indent=2))
        provenance.update(total_gpu=16, worker_count=2, gpu_per_worker=8)
        (root / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    print(json.dumps({"bundle": str(root), "files": len(FILES), "total_gpu": provenance["total_gpu"]}))


if __name__ == "__main__":
    main()
