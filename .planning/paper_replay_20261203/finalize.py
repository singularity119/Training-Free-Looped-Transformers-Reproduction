"""Read the published replay milestone and atomically release its local analysis."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid
import zipfile

from monitor.check import OSS, attempt

HERE = Path(__file__).resolve().parent
PANEL = HERE / "package/data/panel.jsonl"
CACHE = HERE / "readback"
FIGURES = HERE.parents[2] / "资产/figures/paper_replay_20261203"
PATHS = ("native__native", "k2__k2", "sfa__sfa", "k2__sfa", "sfa__k2")


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def atomic_json(path, doc):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def copy_oss(source, target, directory=False):
    cmd = ["/Users/singularity/.local/bin/ossutil", "-e", "oss-cn-zhangjiakou.aliyuncs.com",
           "cp", OSS + "replay/" + source, str(target)]
    if directory:
        cmd += ["-r", "-f", "--job", "4"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode:
        raise RuntimeError(f"OSS read failed for {source}: {(proc.stderr + proc.stdout)[-1800:]}")


def validate_record_dir(path, row):
    verified = read(path / "verified.json")
    require((verified["panel_index"], verified["identity"], verified["paths"]) ==
            (row["panel_index"], row["identity"], len(PATHS)), f"wrong completion marker {path}")
    checks = verified["shared_prefix_checks"]
    for arm in ("k2", "sfa"):
        require(any(c["arm"] == arm and c["consumed"] == 0 for c in checks), f"missing P0 check {path}")
        fork = row["first_divergence"]["token_index"]
        if fork is not None:
            require(any(c["arm"] == arm and c["is_fork"] and c["consumed"] == fork for c in checks),
                    f"missing token-fork check {path}")
    for name in PATHS:
        record = read(path / (name + ".json"))
        arm, history = name.split("__")
        source = row["sources"][history]
        contract = {"panel_index": row["panel_index"], "identity": row["identity"],
                    "benchmark": row["benchmark"], "arm": arm, "history": history,
                    "input_ids": row["input_ids"], "generated_ids": source["generated_ids"],
                    "historical_status": source["outcome"], "gold": row["gold"]}
        require(all(record[k] == v for k, v in contract.items()), f"archived inputs differ: {path}/{name}")
        keys = {v + ".npy" for event in record["events"] for v in event["vectors"].values()}
        with zipfile.ZipFile(path / (name + ".npz")) as archive:
            require(bool(keys) and keys == set(archive.namelist()) and not archive.testzip(),
                    f"incomplete vectors {path}/{name}")


def fetch_row(row):
    folder = f"{row['panel_index']:03d}"
    dest = CACHE / "replay/records" / folder
    if dest.exists():
        try:
            validate_record_dir(dest, row)
            return False
        except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
            # Keep the old copy until its verified replacement is ready.
            pass
    with tempfile.TemporaryDirectory(dir=CACHE / "staging", prefix=folder + "-") as tmp:
        stage = Path(tmp) / folder
        stage.mkdir()
        copy_oss("records/" + folder + "/", stage, directory=True)
        validate_record_dir(stage, row)
        if dest.exists():
            old = CACHE / "quarantine"
            old.mkdir(exist_ok=True)
            dest.rename(old / (folder + "-" + uuid.uuid4().hex))
        stage.rename(dest)
    return True


def published(figdir, phase, selected):
    result = read(figdir / "readback.json")
    require((result["phase"], result["n_questions"], result["n_paths"]) ==
            (phase, len(selected), len(selected) * len(PATHS)), "published analysis scope differs")
    files = ["回放结果.md", "shared_pca_basis.npz", "within_state_geometry.csv",
             "landmark_coverage.csv", "same_prefix_margin_pairs.csv", "same_prefix_margin_summary.csv",
             "absolute_state_projections.csv", "first_fork_token_preferences.csv", "option_scores.csv",
             "sample_by_original_score.csv", "readout_coverage.csv"]
    for name in sorted({r["benchmark"] for r in selected}):
        for stem in ("_window_states", "_answer_approach"):
            files.extend(name + stem + ext for ext in (".png", ".pdf"))
    for f in files:
        require((figdir / f).stat().st_size > 0, f"incomplete published figure bundle: {f}")
    return result


def existing_publication(figdir, phase, selected):
    try:
        return published(figdir, phase, selected)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def finalize(phase, python):
    rows = [json.loads(line) for line in PANEL.open() if line.strip()]
    selected = [r for r in rows if r["canary"] or phase == "full"]
    indices = [r["panel_index"] for r in selected]
    require(len(set(indices)) == len(indices) == (16 if phase == "canary" else 128),
            "frozen panel membership differs")
    for d in (CACHE / "staging", CACHE / "replay/records", FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    out = FIGURES / phase
    receipt = read(attempt / "receipt.json")
    local = CACHE / (phase + ".json")
    # The checkpoint and the figure publication may be on different filesystems.
    # Complete the two atomic publications under one process-lifetime lock.
    with (CACHE / "finalize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if local.exists():
            old = read(local)
            require(old["job_id"] == receipt["modelTrainingJobId"] and old["panel_indices"] == indices,
                    "readback receipt belongs to another job or panel")
            info = existing_publication(out, phase, selected)
            expected_files = ["verified.json"] + [p + ext for p in PATHS for ext in (".json", ".npz")]
            if info and all((CACHE / "replay/records" / f"{i:03d}" / f).is_file()
                            for i in indices for f in expected_files):
                print(json.dumps({"phase": phase, "n_questions": info["n_questions"], "receipt": str(local)}))
                return
        cloud_name = "canary.json" if phase == "canary" else "complete.json"
        with tempfile.TemporaryDirectory(dir=CACHE / "staging") as tmp:
            marker = Path(tmp) / cloud_name
            copy_oss(cloud_name, marker)
            cloud = read(marker)
            if phase == "canary":
                require(cloud == {"verified_rows": len(indices), "records": len(indices) * len(PATHS),
                                  "panel_indices": indices}, "cloud canary verification differs")
            else:
                require(cloud == {"questions": len(indices), "paths": len(indices) * len(PATHS)},
                        "cloud full verification differs")
            marker.replace(CACHE / "replay" / cloud_name)
        with ThreadPoolExecutor(max_workers=4) as pool:
            downloaded = sum(pool.map(fetch_row, selected))
        # A prior interruption can leave a complete figure directory before the receipt.
        if existing_publication(out, phase, selected) is None:
            with tempfile.TemporaryDirectory(dir=FIGURES, prefix="." + phase + "-") as tmp:
                stage = Path(tmp) / "figures"
                cmd = [str(python), str(HERE / "package/analyze.py"), "--panel", str(PANEL),
                       "--results", str(CACHE / "replay"), "--phase", phase, "--output", str(stage)]
                subprocess.run(cmd, check=True)
                published(stage, phase, selected)
                if out.exists():
                    out.rename(FIGURES / ("." + phase + "-previous-" + uuid.uuid4().hex))
                stage.rename(out)
        info = published(out, phase, selected)
        atomic_json(local, {"phase": phase, "job_id": receipt["modelTrainingJobId"],
                    "job_url": receipt["jobViewUrl"], "cloud_marker": OSS + "replay/" + cloud_name,
                    "panel": str(PANEL), "panel_indices": indices, "raw_cache": str(CACHE / "replay"),
                    "analysis": str(out), "readback_utc": datetime.now(timezone.utc).isoformat(),
                    "downloaded_question_directories": downloaded,
                    "reused_question_directories": len(indices) - downloaded, "result": info})
        print(json.dumps({"phase": phase, "n_questions": info["n_questions"], "receipt": str(local)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=("canary", "full"))
    ap.add_argument("--python", required=True, type=Path, help="Python containing NumPy and Matplotlib")
    args = ap.parse_args()
    finalize(args.phase, args.python)
