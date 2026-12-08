"""Build the exact CPU-prepared panel and historical runtime into a deployable archive."""
import argparse
import json
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PKG = ROOT / "package"
PHASE = ROOT.parent / "phase13_2"
SFA = PHASE / "sfa_q35_4b_20261123/resume_pack4_20261124100059/package"
A100 = PHASE / "q35_sfa_window_ablation/lj_loop_adapt_a100_01/package"


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=ROOT / "runtime.tar.gz")
    archive = args.parse_args().output
    panel = [json.loads(line) for line in (PKG / "data/panel.jsonl").read_bytes().split(b"\n") if line]
    if not 0 < len(panel) <= 128 or len({q["identity"] for q in panel}) != len(panel):
        raise ValueError("panel size or identity collision")
    for bench in ("gpqa_main", "logiqa2"):
        count = sum(q["benchmark"] == bench and q["canary"] for q in panel)
        if not 0 < count <= 8:
            raise ValueError((bench, count))
    if not (PKG / "replay.py").is_file():
        raise FileNotFoundError("replay.py")
    files = [(PKG / "data/panel.jsonl", "data/panel.jsonl")]
    files.extend((PKG / n, n) for n in ("replay.py", "analyze.py"))
    files.extend((A100 / n, n) for n in ("bootstrap_env.py", "requirements_gpu.txt"))
    files.extend((SFA / n, "frozen/" + n) for n in ("preflight.py", "evaluation_setup.py", "sfa_runtime.py"))
    files.extend((p, "frozen/" + str(p.relative_to(SFA))) for p in sorted((SFA / "src").rglob("*.py")))
    with tarfile.open(archive, "x:gz") as tar:
        for p, name in files:
            tar.add(p, arcname=name, recursive=False)
    with tarfile.open(archive) as tar:
        assert all(tar.extractfile(name).read() == p.read_bytes() for p, name in files)
    print(f"Packaged {len(panel)} distinct archived questions, {len(files)} verified files")


if __name__ == "__main__":
    main()
