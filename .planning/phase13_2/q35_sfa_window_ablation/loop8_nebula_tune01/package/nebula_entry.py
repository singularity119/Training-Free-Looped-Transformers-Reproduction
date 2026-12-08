import os, sys, json
from pathlib import Path
root=Path(json.loads(Path(__file__).with_name("run.json").read_text())["mount_root"])
os.execv(sys.executable,[sys.executable,str(root/"launch.py")])
