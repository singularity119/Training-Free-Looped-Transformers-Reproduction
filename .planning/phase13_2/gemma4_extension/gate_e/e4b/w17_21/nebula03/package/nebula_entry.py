import os
import sys
from pathlib import Path

root = Path("/data/oss_bucket_0/deltalake/other_sample/users/557030/tflt")
os.execv(sys.executable, [sys.executable, str(root / "g4e17_neb03/entry.py"),
    "--checkpoint", str(root / "frozen_ckpts/google/gemma-4-E4B-it"),
    "--attempt-dir", str(root / "g4er/e4b/w17_21/nebula03")])
