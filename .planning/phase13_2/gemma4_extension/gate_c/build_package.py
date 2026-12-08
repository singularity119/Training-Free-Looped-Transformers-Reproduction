"""Build one Gemma C package from an accepted B deployment and frozen binding."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

repo = Path.cwd()
gate = Path(__file__).resolve().parent
ext = gate.parent
parser = argparse.ArgumentParser()
parser.add_argument("model", choices=("e4b", "12b"))
parser.add_argument("version")
parser.add_argument("accepted_b_package")
args = parser.parse_args()
prior = ext / "gate_b" / args.accepted_b_package
binding_path = ext / "gate_a" / args.model / "runtime_binding.json"
binding = json.loads(binding_path.read_text())
calibration = repo / binding["calibration_manifest"]
rows = [json.loads(line) for line in calibration.open()]
membership = ext / "gate_a" / binding["model_name"] / "profile_v1/calibration_reuse.json"
assert [r["identity"] for r in rows] == json.loads(membership.read_text())["ordered_identities"]
assert len(rows) == 366 and all(r["target_gold_loaded"] is False for r in rows)
dest = gate / args.model / args.version
dest.mkdir(exist_ok=False)
files = {str(p.relative_to(prior)): p for p in (prior / "src").rglob("*.py")}
folder = repo / "scripts/loopscope/gemma4_extension"
files.update({"requirements.txt": prior / "requirements.txt", "entry.py": folder / "acquisition_entry.py",
    "scripts/loopscope/gemma4_extension/acquisition.py": folder / "acquisition.py",
    "inputs/calibration.jsonl": calibration, "inputs/runtime_binding.json": binding_path})
if args.model == "12b":
    files["stage_checkpoint.py"] = prior / "stage_checkpoint.py"
for name, source in files.items():
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, path)
manifest = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "model": args.model, "model_name": binding["model_name"], "files": sorted(files),
    "binding": binding, "accepted_b_package": str(prior), "members": 366, "batch_size": 1,
    "workers_per_gpu": 1, "allocated_gpus": 16, "quota_project": "a100_agi_large_16"}
(dest / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(dest)
