#!/usr/bin/env python3
"""Export committed five-benchmark acquisition without changing historical runs."""
import argparse
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE = "/jindofs_temp/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/inference"
OVERLAY = "/jindofs_temp/users/557030/tflt/phase12/data/gate_a_qwen_alignment_20261027T065936Z/inference"


def build(output, attempt, job_name, phase, preflight_root=None, prior_roots=(), packing=1, source_commit=None,
          user_waived_long_preflight=False, packing_plan=None, population_plan=None, prior_job_ids=(), resource_profile="h20_8"):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])
    branch = git("branch", "--show-current").decode().strip()
    head = git("rev-parse", "HEAD").decode().strip()
    commit = git("rev-parse", source_commit or "HEAD").decode().strip()
    if branch != "loopscope" or Path(git("rev-parse", "--show-toplevel").decode().strip()) != ROOT:
        raise ValueError("dedicated loopscope checkout required")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                    "4f59bd93eca4da3cbf458a93508f91c5b23912bc", commit], check=True)
    if not re.fullmatch(r"five_bench_[A-Za-z0-9_]+", attempt) or not re.fullmatch(r"[A-Za-z0-9_]{8,32}", job_name):
        raise ValueError("invalid fresh attempt or platform name")
    if resource_profile not in ("h20_8", "a100_16", "a100_6"):
        raise ValueError("unsupported resource profile")
    if resource_profile.startswith("a100_") and (phase != "formal" or packing != 3):
        raise ValueError("A100 continuation requires formal packing three")
    family = "A100" if resource_profile.startswith("a100_") else "H20"
    total_cards = (6 if resource_profile == "a100_6" else 16) if family == "A100" else (1 if phase == "preflight" else 8)
    local_cards = 1 if resource_profile == "a100_6" else min(8, total_cards)
    quota = None if resource_profile == "a100_6" else ("a100_agi_large_16" if family == "A100" else "h20_agi_large_16")
    if phase not in ("preflight", "formal") or packing not in ((3,) if family == "A100" else (1, 2)):
        raise ValueError("unsupported execution class or packing")
    if phase == "preflight" and (preflight_root or prior_roots or packing != 1 or user_waived_long_preflight):
        raise ValueError("initial long-budget preflight uses one independent worker")
    if phase == "formal" and not preflight_root and not user_waived_long_preflight:
        raise ValueError("formal requires an independently verified preflight root")
    if packing_plan is not None:
        sys.path.insert(0, str(ROOT / "src"))
        from tflt.loopscope.phase12_followup_packing import validate_plan
        validate_plan(packing_plan)
        if packing_plan["total_cards"] != total_cards or packing_plan.get("gpu_family", "H20") != family or packing_plan["packing"] != packing:
            raise ValueError("packing plan resource profile differs")
        if phase != "formal" or packing not in (2, 3):
            raise ValueError("prepared packing plan requires formal independent-slot packing")
    if user_waived_long_preflight and (preflight_root is not None or packing != 1 and packing_plan is None):
        raise ValueError("user waiver requires packing one or the explicit prepared packing plan")
    if population_plan is not None:
        sys.path.insert(0, str(ROOT / "src"))
        from tflt.loopscope.phase12_followup_population import validate_plan
        validate_plan(population_plan)
        if phase != "formal":
            raise ValueError("reduced population is formal acquisition only")
    paths = ["src/tflt", "scripts/loopscope", "configs/loopscope/phase11_panel.json",
             "configs/loopscope/phase12_lingjing.json"]
    if commit == head and git("diff", "--name-only", "HEAD", "--", *paths).strip():
        raise ValueError("runtime must be committed before export")
    output.mkdir(parents=True, exist_ok=False)
    cloud = Path("/jindofs_temp/users/557030/tflt/phase12/gate_c") / attempt
    oss = "oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/" + attempt + "/"
    info = {"source_branch": branch, "source_commit": commit, "source_root": str(ROOT),
            "gate": "C_FIVE_BENCH", "contains_model_or_data": False, "target_gold_loaded": False}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit, "--", *paths))) as source:
        with tarfile.open(output / "runtime.tar.gz", "w:gz") as target:
            for member in source.getmembers():
                target.addfile(member, source.extractfile(member) if member.isfile() else None)
            data = json.dumps(info).encode()
            entry = tarfile.TarInfo("bundle-info.json")
            entry.size = len(data)
            target.addfile(entry, io.BytesIO(data))
    base = json.loads(git("show", commit + ":configs/loopscope/phase12_lingjing.json"))
    cells = ("native", "loop_k2", "current_t_k2_l05", "loop_k3", "fixed_t0_k3_l09")
    specs = [{"cell_key": cell, "max_new_tokens": 64, "min_new_tokens": 64,
              "prompt_tokens": 128} for cell in cells]
    specs += [{"cell_key": cell, "max_new_tokens": limit, "min_new_tokens": limit,
               "prompt_tokens": 5419} for cell, limit in
              (("native", 32768), ("current_t_k2_l05", 38912), ("fixed_t0_k3_l09", 38912))]
    config = {"phase": phase, "source_commit": commit, "cloud_root": str(cloud), "oss_root": oss,
              "model_mount": base["model_mount"], "model": base["model"],
              "model_revision": "UNVERIFIED_OSS_COPY", "target_gold_loaded": False,
              "total_cards": total_cards, "packing": packing,
              "resource_profile": resource_profile, "gpus_per_node": local_cards,
              "nodes": total_cards // local_cards,
              "quota_project": quota, "gpu_family": family, "gpu_memory_gib": 80 if family == "A100" else 96,
              "timeout_seconds": 172800 if phase == "preflight" else 604800,
              "preflight_root": str(preflight_root) if preflight_root else None,
              "preflight_status": "USER_WAIVED_LONG_PREFLIGHT" if user_waived_long_preflight else "REQUIRED",
              "preflight_waiver": {"authority": "direct_user_instruction_20261028",
                  "instruction": "不要预检，直接挂全量8卡，原遇见任务我已经中断",
                  "long_budget_memory_and_throughput": "UNMEASURED"} if user_waived_long_preflight else None,
              "preflight_specs": specs if phase == "preflight" else [],
              "prior_roots": [str(p) for p in prior_roots],
              "prior_job_ids": list(prior_job_ids),
              "packing2_plan": packing_plan,
              "population_plan": population_plan,
              "prepared_only": packing_plan is not None,
              "inference_files": {b: BASE + "/" + b + ".jsonl" for b in
                                  ("autologi", "aime2025", "zebralogic", "livecodebench")},
              "planned_records": 160370, "max_new_tokens": {"default": 32768, "aime2025": 38912},
              "rollouts_per_question": {"default": 1, "aime2025": 64},
              "sampling": {"do_sample": True, "temperature": .7, "top_p": .8, "top_k": 20,
                           "presence_penalty": 1.5, "presence_scope": "generated_only_unique_additive_before_warpers",
                           "repetition_penalty": 1.0, "num_beams": 1, "use_cache": True},
              "seed_rule": "20261026+64*canonical_index+rollout_index; paired across five cells",
              "name_aliases": {"p5": "AutoLogi2458/AIME2025_30x64/Zebra1000/LCB167/Super26529",
                               "i4": base["model"], "v1": "fivebench nativechat + Super5shot overlay",
                               "r": "complete raw text/token/runtime; no scoring"},
              "walltime_note": "Operational attempt deadline, not a scientific generation cutoff or cost estimate"}
    config["inference_files"]["supergpqa"] = OVERLAY + "/supergpqa_5shot_cot.jsonl"
    if population_plan is not None:
        config["planned_records"] = population_plan["expected_n"]
        config["rollouts_per_question"] = population_plan["rollouts_per_question"]
        config["name_aliases"]["p5"] = "Auto1000/AIME30x8/Zebra1000/LCB167/Super1000"
    submission = dict(base["submission_base"], job_name=job_name,
                      gpu_type=("A100" if resource_profile == "a100_6" else "A100-8x-640G") if family == "A100" else ("H20" if phase == "preflight" else "H20-8x"),
                      train_node_num=config["total_cards"], quota_project=quota,
                      entry_file=str(cloud / "start.py"),
                      training_start_params=" " + shlex.join(["--root", str(cloud)]))
    if quota is None:
        submission.pop("quota_project", None)
    if family == "A100":
        submission["benchmark"] = "odps://sec_large_dev/tables/xinghe_llm_benchmark/ds=20231225"
    for name, value in (("experiment.json", config), ("submission.json", submission), ("bundle-info.json", info)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    (output / "start.py").write_bytes(git("show", commit + ":scripts/loopscope/phase12_followup_start.py"))
    return {"status": "FIVE_BENCH_BUNDLE_READY", "source_commit": commit, "phase": phase,
            "cloud_root": str(cloud), "oss_root": oss, "cards": config["total_cards"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--job-name", required=True)
    p.add_argument("--phase", choices=("preflight", "formal"), required=True)
    p.add_argument("--preflight-root", type=Path)
    p.add_argument("--prior-root", type=Path, action="append", default=[])
    p.add_argument("--packing", type=int, default=1)
    p.add_argument("--source-commit", help="reuse the exact passing preflight runtime despite unrelated shared HEAD advances")
    p.add_argument("--user-waived-long-preflight", action="store_true",
                   help="record the user's explicit waiver; does not claim a passing GPU preflight")
    p.add_argument("--packing-plan", type=Path)
    p.add_argument("--population-plan", type=Path)
    p.add_argument("--resource-profile", choices=("h20_8", "a100_16", "a100_6"), default="h20_8")
    p.add_argument("--prior-job-id", type=int, action="append", default=[])
    a = p.parse_args()
    print(json.dumps(build(a.output_dir, a.attempt, a.job_name, a.phase,
                           a.preflight_root, a.prior_root, a.packing, a.source_commit,
                           a.user_waived_long_preflight,
                           json.loads(a.packing_plan.read_text()) if a.packing_plan else None,
                           json.loads(a.population_plan.read_text()) if a.population_plan else None,
                           a.prior_job_id, a.resource_profile)), flush=True)
