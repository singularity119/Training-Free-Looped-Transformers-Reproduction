"""Package the Gemma evaluation using the accepted C environment and E spectral dependencies."""
import json
import shutil
import subprocess
from pathlib import Path

window = Path(__file__).resolve().parent
repo = Path.cwd().resolve()
phase = repo / ".planning/phase13_2"
source = repo / "scripts/loopscope/gemma4_extension"
c_bundle = phase / "gemma4_extension/gate_c/e4b/package02"
files = {}
for prior in [phase / "gate_e/bundle_v1", c_bundle]:
    for old in (prior / "src").rglob("*.py"):
        relative = old.relative_to(prior)
        files[str(relative)] = old
for file in (repo/"src/tflt/loopscope/gemma4_extension").glob("*.py"):
    files[str(file.relative_to(repo))] = file
for name in ["acquisition.py","acquisition_entry.py","preflight.py","evaluation_worker.py","evaluation_entry.py"]:
    files["scripts/loopscope/gemma4_extension/"+name] = source/name
files.update({"entry.py":source/"evaluation_entry.py","requirements.txt":c_bundle/"requirements.txt",
              "inputs/runtime_binding.json":c_bundle/"inputs/runtime_binding.json"})
files["scripts/loopscope/gemma4_extension/acquisition.py"] = c_bundle/"scripts/loopscope/gemma4_extension/acquisition.py"
files["scripts/loopscope/gemma4_extension/acquisition_entry.py"] = c_bundle/"entry.py"
for name in ["manifest.json","formal.jsonl"]:
    files["inputs/"+name] = window/"freeze_v1"/name
for path in files.values():
    assert path.is_file(), path
dest = window/"package01"
dest.mkdir(exist_ok=False)
for name, path in files.items():
    target = dest/name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,target)
manifest = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                files=sorted(files),model="e4b",window=[17,21],members=2143,configurations=18,
                expected_pairs=38574, environment_source=str(c_bundle),allocated_gpus=16)
(dest/"package_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
