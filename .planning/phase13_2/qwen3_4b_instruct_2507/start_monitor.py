"""Attach the single local script observer to an accepted model-specific job."""
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1]).resolve()
receipt = json.loads((root.parent / "receipt.json").read_text())
assert receipt["modelTrainingJobId"]
command = [sys.executable, str(Path(__file__).with_name("watch.py").resolve()), "--root", str(root)]
with (root / "observer_started.json").open("x") as record:
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    json.dump({"pid": process.pid, "command": command, "started_unix": time.time(),
               "job_id": receipt["modelTrainingJobId"], "interval_seconds": 30,
               "on_terminal": "wake exact Gate C executor; ACK then validate or repair",
               "executor": "01a1e59a-9e0f-76b0-84c4-5cdba42fac22",
               "planning": "01a1e477-3590-7042-ae01-13cb36a554ea"}, record, indent=2)
print(process.pid)
