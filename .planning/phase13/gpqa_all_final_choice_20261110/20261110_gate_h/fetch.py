import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
P11 = HERE.parents[2] / "phase11"
D14 = P11 / "gate_d14_bundle_packed2_h20agi_20261027/independent-terminal-20261028T013253Z"
OSS = "oss://sampool-bucket/deltalake/other_sample"
ENDPOINT = "oss-cn-zhangjiakou.aliyuncs.com"
TOOL = "/Users/singularity/.local/bin/ossutil"


def get(uri, path):
    if path.exists():
        return "local"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [TOOL, "cat", uri, "-e", ENDPOINT, "-q", "--retry-times", "1",
         "--connect-timeout", "5", "--read-timeout", "15"],
        capture_output=True, timeout=40,
    )
    if result.returncode:
        return f"exit {result.returncode}: {result.stderr.decode(errors='replace')[:300]}"
    if path.suffix == ".jsonl":
        for line in result.stdout.splitlines():
            json.loads(line)
    else:
        json.loads(result.stdout)
    with path.open("xb") as out:
        out.write(result.stdout)
    return "fetched"


def d14_members():
    manifest = json.loads((D14 / "raw-output-oss-manifest.json").read_text())
    for shard in manifest:
        assert len(shard["indices"]) == len(shard["complete_objects"])
        for i, uri in zip(shard["indices"], shard["complete_objects"]):
            assert uri.endswith(f"/{i:06d}.json")
            yield uri, HERE / f"raw/D14/{shard['cell']}/{i:06d}.json"


def phase14_roots():
    gate = HERE.parents[2] / "phase14/gate_d"
    return json.loads((gate / "d5_reparse_final_20261108/package/config.json").read_text())["roots"]


def phase14_members():
    gate = HERE.parents[2] / "phase14/gate_d"
    for group, root in phase14_roots().items():
        prefix = root.replace("/jindofs_temp", OSS, 1) + f"/groups/{group}/attempts/formal1/workers/"
        result = subprocess.check_output([TOOL, "ls", prefix, "--recursive", "--short-format",
                                          "-e", ENDPOINT, "--connect-timeout", "5",
                                          "--read-timeout", "15"], text=True, timeout=40)
        objects = [uri for uri in result.splitlines()
                   if uri.startswith(prefix) and re.fullmatch(r"[^/]+/records/[0-9]{3}\.jsonl", uri[len(prefix):])]
        assert sorted(int(Path(uri).stem) for uri in objects) == list(range(448)), (group, len(objects))
        for uri in objects:
            yield uri, HERE / f"raw/Phase14/{group}/{Path(uri).stem}.json"
        config = gate / ("d3_sp_precision_20261108/sp" if group == "SP"
                         else f"d1_20261108/{group.lower()}") / "package/runtime_config.json"
        pool = json.loads(config.read_text())["gpqa_pool"].replace("/jindofs_temp", OSS, 1)
        yield pool, HERE / f"raw/Phase14/{group}/pool.json"


def run(members, name):
    members = list(members)
    assert len({path for _, path in members}) == len(members)
    with (HERE / f"{name}_fetch.jsonl").open("x") as log:
        def one(item):
            uri, path = item
            try:
                status = get(uri, path)
            except (ValueError, subprocess.TimeoutExpired) as error:
                status = type(error).__name__
            return dict(uri=uri, path=str(path.relative_to(HERE)), status=status)
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as workers:
            for n, row in enumerate(workers.map(one, members), 1):
                log.write(json.dumps(row) + "\n")
                if n % 100 == 0 or n == len(members):
                    log.flush()
                    print(f"{name}: {n}/{len(members)} checked", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["phase14"]:
        run(phase14_members(), "Phase14")
    elif sys.argv[1:] == ["phase14-panels"]:
        run(((root.replace("/jindofs_temp", OSS, 1) + "/inputs/panel.jsonl",
              HERE / f"raw/Phase14/{group}/panel.jsonl")
             for group, root in phase14_roots().items()), "Phase14_panels")
    else:
        closure = json.loads((D14 / "launch/formal-attempt1/closure/closure.json").read_text())
        pools = sorted({job["pool"] for job in closure["registry"]["jobs"]})
        members = [
            (path.replace("/jindofs_temp", OSS, 1), HERE / f"raw/D14/pool-{n}.json")
            for n, path in enumerate(pools)
        ]
        run([*members, *d14_members()], "D14")
