"""Skill watcher with one additional event for the platform feasibility question."""
import importlib.util
import json
from pathlib import Path
import time

source = (Path(__file__).resolve().parents[3] /
          "logiqa_bbh18_20261110/monitor/watch.py")
spec = importlib.util.spec_from_file_location("phase13_script_monitor", source)
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class NebulaWatch(monitor.Watch):
    def tick(self):
        active = super().tick()
        evidence = self.root / "first_generation.json"
        if evidence.exists() and active:
            first = json.loads(evidence.read_text())
            self.event("first_generation:" + first["task_id"], time.time())
            for path in sorted(self.root.glob("first_generation_node*_g*.json")):
                row = json.loads(path.read_text())
                self.event(f"generation_resumed:{row['task_id']}:node{row['node']}:g{row['generation']}",
                           time.time())
            self.persist()
        return active


if __name__ == "__main__":
    monitor.Watch = NebulaWatch
    monitor.main()
