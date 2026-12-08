"""Stage the frozen 12B checkpoint using its manifest names and byte counts."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import time


def mount_info(path, lines):
    matches = []
    for line in lines:
        fields, detail = line.split(" - ", 1)
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields.split()[4]))
        if path == mount or mount in path.parents:
            matches.append((len(mount.parts), str(mount), detail.split()[0]))
    _, mount, fs = max(matches)
    return mount, fs


def inventory(directory):
    result = {}
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"unexpected entry: {path.name}")
        result[path.name] = path.stat().st_size
    return result


def copy_checkpoint(source, target, deadline):
    manifest = source / "FREEZE_MANIFEST.json"
    data = json.loads(manifest.read_text())
    if data["repository"] != "google/gemma-4-12B-it":
        raise ValueError("incorrect frozen repository")
    sizes = {}
    for item in data["files"]:
        name, size = item["name"], item["size"]
        if Path(name).name != name or not name or name in sizes or name == manifest.name:
            raise ValueError(f"invalid manifest entry {name!r}")
        if type(size) is not int or size < 0:
            raise ValueError(f"invalid byte count for {name}")
        sizes[name] = size
    if sum(sizes.values()) != data["total_bytes"]:
        raise ValueError("manifest total mismatch")
    sizes[manifest.name] = manifest.stat().st_size
    if inventory(source) != sizes:
        raise ValueError("source inventory differs from manifest")
    free = shutil.disk_usage(target.parent).free
    print("staging bytes/free", sum(sizes.values()), free, flush=True)
    if free < sum(sizes.values()):
        raise OSError("insufficient staging space")
    target.mkdir()
    started = time.monotonic()
    for name, size in sizes.items():
        copied = 0
        print("copy start", name, size, time.time(), flush=True)
        with (source/name).open("rb") as inp, (target/name).open("xb") as out:
            while True:
                if time.time() >= deadline:
                    raise TimeoutError("staging deadline reached")
                chunk = inp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                copied += len(chunk)
                if copied % (1024**3) == 0:
                    print("copy progress", name, copied, time.monotonic()-started, flush=True)
        if copied != size:
            raise ValueError(f"copy size mismatch for {name}")
    if inventory(target) != sizes:
        raise ValueError("staged inventory differs from manifest")
    print("copy verified", len(sizes), sum(sizes.values()), time.monotonic()-started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    src = mount_info(args.source.resolve(), mounts)
    dst = mount_info(args.target.parent.resolve(), mounts)
    print("source and staging mounts", src, dst, flush=True)
    if dst[1] not in {"overlay", "xfs", "ext4", "btrfs"} or os.stat(args.source).st_dev == os.stat(args.target.parent).st_dev:
        raise ValueError("staging requires a distinct node disk filesystem")
    copy_checkpoint(args.source, args.target, args.deadline)
