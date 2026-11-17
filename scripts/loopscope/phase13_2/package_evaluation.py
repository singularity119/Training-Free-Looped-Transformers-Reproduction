#!/usr/bin/env python3
"""Generate a fresh Gate E package from the frozen input and exact runtime files."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=repo, text=True).strip()
    if branch != "loopscope":
        raise ValueError("dedicated branch required")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    output.mkdir(parents=True, exist_ok=False)
    scripts = ["evaluation_entry.py", "evaluation_worker.py", "evaluation_setup.py", "acquisition_entry.py", "acquisition.py",
               "preflight.py", "prepare_preflight_inputs.py", "bootstrap_env.py", "requirements_gpu.txt"]
    files = {"scripts/loopscope/phase13_2/" + f: repo / "scripts/loopscope/phase13_2" / f for f in scripts}
    files.update({"entry.py": repo / "scripts/loopscope/phase13_2/evaluation_entry.py",
                  "inputs/manifest.json": args.freeze / "manifest.json",
                  "inputs/formal.jsonl": args.freeze / "formal.jsonl"})
    # Static recursive closure includes imports inside functions, without importing Torch locally.
    pending = list(files.values())
    seen = set()
    while pending:
        source = pending.pop()
        if source in seen or source.suffix != ".py":
            continue
        seen.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    base = source.parent
                    for _ in range(node.level - 1):
                        base = base.parent
                    target = base.joinpath(*(node.module or "").split("."))
                    modules.append(target)
                elif node.module and node.module.startswith("tflt"):
                    modules.append(repo / "src" / node.module.replace(".", "/"))
            elif isinstance(node, ast.Import):
                modules += [repo / "src" / n.name.replace(".", "/") for n in node.names if n.name.startswith("tflt")]
            for module in modules:
                candidate = module.with_suffix(".py")
                if not candidate.exists():
                    candidate = module / "__init__.py"
                if not candidate.exists() or not candidate.is_relative_to(repo / "src"):
                    continue
                files[str(candidate.relative_to(repo))] = candidate
                pending.append(candidate)
                for parent in candidate.parents:
                    if parent == repo / "src":
                        break
                    init = parent / "__init__.py"
                    if init.exists():
                        files[str(init.relative_to(repo))] = init
                        pending.append(init)
    for destination, source in files.items():
        target = output / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    record = dict(kind="GATE_E_TWO_WINDOW_PACKAGE", branch=branch, commit=commit,
        files={k: str(v) for k,v in files.items()}, target_gold_loaded=False,
        windows=[[15,19],[13,17]], pairs_per_window=38574, generation_budget=8192,
        resource="16 GPUs; A100 first window/H20 second window; independent batch1; device-local measured packing",
        deadline="submission outer ceiling; inner full-budget estimate from live packing probe",
        executor="01a1e770-1fbf-7452-9325-636ddff46680")
    (output / "package_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"package": str(output), "files": len(files), "commit": commit}))


if __name__ == "__main__":
    main()
