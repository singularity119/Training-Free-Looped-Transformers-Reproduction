"""Bounded exact-job observation for the executor's quiet full-acquisition monitor."""
import json
from pathlib import Path
import sys
from observe import observe


def main(run):
    state, terminal = observe(run)
    tmp = run / "monitor.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    tmp.replace(run / "monitor.json")
    status = state["jobStatus"].upper()
    phase = {"NEW":"waiting","PENDING":"waiting","QUEUEING":"waiting","QUEUING":"waiting",
             "WAITING":"waiting","RUNNING":"running","SUCCESS":"success","SUCCEEDED":"success",
             "COMPLETED":"success","FINISHED":"success","FAILED":"failed","FAIL":"failed",
             "STOPPED":"failed","CANCELED":"failed","CANCELLED":"failed"}.get(status,"unknown")
    revision = "scheduler_"+status
    if any("failure" in key for key in state.get("node_markers",{})):
        phase,revision = "failed","node_failure"
    print(json.dumps(dict(tasks=[dict(id="job-"+str(state["modelTrainingJobId"]),state=phase,
                                      evidence_revision=revision)],validation="pending")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
