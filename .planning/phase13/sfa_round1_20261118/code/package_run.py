"""Build one fresh, directly mounted Lingjing deployment. Does not submit."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import sys

BASE = Path(__file__).resolve().parents[1]
HIST = BASE.parent / "logiqa_bbh18_20261110/repair5_20261116165644"
sys.path[:0] = [str(HIST / "package/runtime/src"), str(HIST / "package/runtime/scripts/loopscope")]
from sfa_worker import cells


def dump(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("smoke","formal"))
    p.add_argument("--verification", type=Path)
    p.add_argument("--missing", type=Path)
    p.add_argument("--packing", type=int, default=1)
    args = p.parse_args()
    smoke = args.mode == "smoke"
    if not smoke:
        if not args.verification or not args.verification.is_file():
            raise ValueError("formal requires this round's smoke verification")
        proof = json.loads(args.verification.read_text())
        if not (proof["mode"] == "smoke" and proof["complete"] and proof["expected"] ==
                proof["unique_valid"] == 8 and proof["missing_count"] == 0):
            raise ValueError("incomplete smoke verification")
    if not 1 <= args.packing <= 6 or (smoke and args.packing != 1):
        raise ValueError("invalid packing")
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%d%H%M%S")
    name = args.mode + "_" + stamp
    run = BASE / "attempts" / name
    run.mkdir(parents=True, exist_ok=False)
    package = run / "package"
    cloud = "/jindofs_temp/users/557030/tflt/phase13/sfa1_20261118/" + name
    oss = "oss://sampool-bucket/deltalake/other_sample" + cloud.removeprefix("/jindofs_temp")
    hist = HIST / "package"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(hist / "runtime", package / "runtime", ignore=ignore)
    for f in ("sfa_runtime.py", "sfa_worker.py"):
        shutil.copyfile(BASE / "code" / f, package / "runtime/scripts/loopscope" / f)
    shutil.copyfile(BASE / "code/bootstrap.py", package / "bootstrap.py")
    shutil.copyfile(hist / "setup_cu121.sh", package / "setup_cu121.sh")
    shutil.copytree(BASE / "inputs", package / "inputs", ignore=ignore)
    if args.verification:
        shutil.copyfile(args.verification, package / "smoke_verification.json")
    if args.missing:
        shutil.copyfile(args.missing, package / "missing_keys.json")
    cards = 1 if smoke else 16
    config = dict(mode=args.mode, cards=cards, packing=args.packing, root=cloud,
                  output=cloud + "/output", cells=cells(), missing_only=bool(args.missing),
                  max_new_tokens=4 if smoke else 8192, base_seed=20261118, model_seed=20261104,
                  model_source="existing_phase13_oss", model_dir="/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507",
                  window_zero_based_inclusive=[15,18], k=2, iteration_mode="block", cache_strategy="first",
                  decode_mode="full", target_gold_loaded=False)
    dump(package / "config.json", config)
    submit = json.loads((HIST / "submission.json").read_text())
    desc = ("小卡池单A100短预检，四题集各取最长prompt、两种策略共8条，每条最多4个生成token。"
            if smoke else "在a100_agi_large_16用16张A100完成四题集双策略16组、每题最多8192生成token。")
    if args.missing:
        desc += "本次按回读缺失唯一键续跑。"
    submit.update(job_name="expr_s"+("s" if smoke else "f")+"_i4_p1_r_"+stamp,
                  model_task_desc="阶段13原Qwen3-4B-Instruct-2507的SFA首轮。"+desc+"保存原始token、方向计时和覆盖证据。",
                  entry_file=cloud+"/bootstrap.py", training_start_params=" --config "+cloud+"/config.json --execute",
                  gpu_type="A100" if smoke else "A100-8x-640G", train_node_num=cards)
    if smoke:
        del submit["quota_project"]
    else:
        submit["quota_project"] = "a100_agi_large_16"
    if len(submit["entry_file"].encode()) > 98:
        raise ValueError("entry exceeds Lingjing supported path")
    dump(run / "submission.json", submit)
    dump(run / "deployment.json", dict(package=str(package), oss_root=oss, mount_root=cloud,
                                       historical_runtime=str(hist / "runtime")))
    shutil.copyfile(HIST / "submit_once.py", run / "submit_once.py")
    print(run)


if __name__ == "__main__":
    main()
