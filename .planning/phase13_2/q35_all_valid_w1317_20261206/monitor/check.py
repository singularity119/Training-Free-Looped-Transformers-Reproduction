import json
import os
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,'/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase13/sfa_round1_20261118/nebula/code')
from check_nebula import CLI, WAIT, platform, save, now
sys.path.insert(0, str(Path.home()/".codex/skills/script-task-monitor/scripts"))
from nebula_reschedule import classify
p=Path(__file__).resolve().parent
r=json.loads((p.parent/"receipt.json").read_bytes())
s=platform(r)
task_id = r["task_id"]
row = dict(id=task_id, state=s["state"])
witness_path = p/"running-witness.json"
if s["task_status"] in {"RUNNING", "TRAINING"} and s["application_status"] not in WAIT:
    save(witness_path, dict(task_id=task_id, at=time.time()))
elif s["state"] == "waiting" or s["application_status"] in WAIT:
    env = dict(os.environ, PATH=str(CLI.parent) + ":" + os.environ.get("PATH", ""))
    args = [str(CLI), "task", "timeline", task_id, "-j", r["project"], "--output", "json"]
    events = json.loads(subprocess.check_output(args, env=env, timeout=28))
    witness = json.loads(witness_path.read_bytes()) if witness_path.exists() else None
    state, episode = classify(dict(task_id=task_id, status=s["task_status"]),
                              dict(status=s["application_status"]), events, witness)
    if episode and state == "waiting":
        row.update(state=state, nebula_reschedule_episode=episode)
save(p/"platform.json", dict(s, task_id=task_id, observed_at=now(), state=row["state"]))
print(json.dumps(dict(tasks=[row], validation="pending")))
