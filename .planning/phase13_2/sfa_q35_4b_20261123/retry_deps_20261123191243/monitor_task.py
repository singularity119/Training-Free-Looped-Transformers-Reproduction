import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
previous = root.parents[2] / "phase13/sfa_round1_20261118/nebula/code"
sys.path.insert(0, str(previous))
from check_nebula import now, platform, save

receipt = json.loads((root / "receipt.json").read_text())
status = platform(receipt)
save(root / "monitor.json", dict(status, task_id=receipt["task_id"], observed_at=now()))
print(json.dumps(dict(tasks=[dict(id="nebula-" + receipt["task_id"], state=status["state"])],
                      validation="pending")))
