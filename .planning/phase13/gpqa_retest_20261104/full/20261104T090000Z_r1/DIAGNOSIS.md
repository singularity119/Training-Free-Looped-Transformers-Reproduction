# Formal attempt2: platform-rank coordinator repair

Prior task5025910/job4451394 FAILED. User supplied process_7.log FileExistsError at bootstrap evidence.mkdir; cloud failure receipt shows sibling SIGTERM after64.8s during torch wheel download. Eight A10080GB devices and old model mount were present. No output objects under old output prefix; no model generation started.

Root cause: platform PyTorch launches8 entry processes; Gate E/F new bootstrap lacked historical LOCAL_RANK nonzero exit. Fix selects only LOCAL_RANK0 coordinator, verifies one-node8-rank topology, records launcher env. All others exit before mkdir/setup. Keep exist_ok=False to preserve write-once evidence; do not mask collision.

Targeted regression3/3 pass: exactly one of8 ranks selected;7 concurrent nonzero real subprocess entries exit0 without touching existing directory; wrong coordinator topology fails. git diff --check0. No protected core or scientific changes. No CUDA incompatibility established; cu121 remains selected. 8 cards×6 workers, batch1,8192,prompt/model/18groups/two waves unchanged. Fresh run and formal2 attempt; all8064 pairs missing from prior attempt. Prior evidence preserved under20261104T084300Z/failure_readback. Monitor paused during repair and will retarget same directory after verified receipt, cadence600s.
