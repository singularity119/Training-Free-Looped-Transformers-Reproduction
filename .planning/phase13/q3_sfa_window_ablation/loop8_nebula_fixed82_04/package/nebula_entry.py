"""One MDL process per node. Each process owns eight GPUs with eight workers per GPU."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal


def node_rank(env):
    rank, world = int(env.get("RANK",0)), int(env.get("WORLD_SIZE",1))
    if world != 1 or rank != 0:
        raise ValueError(f"expected one process per node: rank={rank}, world={world}")
    return rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    root = args.root or Path(json.loads(Path(__file__).with_name("run.json").read_text())["mount_root"])
    config = json.loads((root / "config.json").read_text())
    spec = importlib.util.spec_from_file_location("sfa_bootstrap", root / "bootstrap.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    expected, wall = bootstrap.validate_config(config)
    if expected != root or (config["mode"], config["cards"], config["packing"], config["batch_size"]) != ("formal", 8, 8, 2):
        raise ValueError("frozen Nebula formal topology or mounted run root differs")
    rank = node_rank(os.environ)
    print(f"Qwen3 ordinary Loop fixed 8x2 full-panel inference node {rank}, GPUs 8, root {root}", flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")

    signal.signal(signal.SIGTERM, interrupt)
    bootstrap.run_leader(config, root, wall, rank, 8)


if __name__ == "__main__":
    main()
