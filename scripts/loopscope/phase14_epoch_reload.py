"""Cloud-only fresh reload, staging sequential reads off the OSS mount first."""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-root", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    start = time.monotonic()

    def progress(stage, **extra):
        value = dict(stage=stage, pid=os.getpid(), elapsed_seconds=time.monotonic() - start, **extra)
        (output / "reload_progress.json").write_text(json.dumps(value))

    faulthandler.dump_traceback_later(180, repeat=True)
    local = Path(args.source_root)
    if not str(local.resolve()).startswith("/tmp/phase14_checkpoint_"):
        raise ValueError("EXPECTED_CLOUD_LOCAL_CHECKPOINT")
    progress("fresh_model_and_local_checkpoint_reload")
    from phase14_preflight import reload_check
    reload_check(SimpleNamespace(model_path=args.model_path, reload=str(local / "checkpoint")))
    result = json.loads((local / "reload.json").read_text())
    published = []
    for source in sorted(local.rglob("*")):
        if not source.is_file() or source.name == "reload.json":
            continue
        relative = source.relative_to(local)
        progress("publishing", file=str(relative))
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
        size = source.stat().st_size
        if destination.stat().st_size != size:
            raise RuntimeError("PUBLISHED_CHECKPOINT_SIZE_MISMATCH")
        published.append(dict(file=str(relative), bytes=size))
    result.update(checkpoint_read_path="cloud_local_save_then_independent_reload", elapsed_seconds=time.monotonic() - start,
                  published_files=published, persisted_path=str(output / "checkpoint"))
    (output / "reload.json").write_text(json.dumps(result))
    progress("complete")
    shutil.rmtree(local)
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
