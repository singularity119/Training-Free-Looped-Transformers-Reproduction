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
    args = parser.parse_args()
    output = Path(args.output)
    start = time.monotonic()

    def progress(stage, **extra):
        value = dict(stage=stage, pid=os.getpid(), elapsed_seconds=time.monotonic() - start, **extra)
        (output / "reload_progress.json").write_text(json.dumps(value))

    faulthandler.dump_traceback_later(180, repeat=True)
    with tempfile.TemporaryDirectory(prefix="phase14_reload_") as directory:
        local = Path(directory)
        (local / "checkpoint").mkdir()
        for relative in ("checkpoint/weights.pt", "checkpoint/config.json", "synthetic_reference.pt"):
            progress("staging", file=relative)
            shutil.copyfile(output / relative, local / relative)
            if (output / relative).stat().st_size != (local / relative).stat().st_size:
                raise RuntimeError("RELOAD_STAGED_SIZE_MISMATCH")
        progress("fresh_model_and_local_checkpoint_reload")
        from phase14_preflight import reload_check
        reload_check(SimpleNamespace(model_path=args.model_path, reload=str(local / "checkpoint")))
        result = json.loads((local / "reload.json").read_text())
        result.update(checkpoint_read_path="local_scratch_sequential_copy", elapsed_seconds=time.monotonic() - start)
        (output / "reload.json").write_text(json.dumps(result))
        progress("complete")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
