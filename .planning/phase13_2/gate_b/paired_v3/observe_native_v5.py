import importlib.util
import threading
import signal
from pathlib import Path

root = Path(__file__).resolve().parent
script = root.parents[3] / "scripts/loopscope/phase13_2/watch_attempt.py"
spec = importlib.util.spec_from_file_location("watch", script)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
locks = []
watches = []
stop = threading.Event()
for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, lambda *_: stop.set())
try:
    for policy in ("../native_retry_v5", "../fused_retry_v4"):
        lock = m.lock_root(root / policy)
        if lock is None:
            raise RuntimeError("duplicate observer")
        locks.append(lock)
        watches.append(m.Watch(root / policy))
    active = watches[:]
    while active and not stop.is_set():
        active = [watch for watch in active if watch.tick()]
        if active:
            stop.wait(30)
finally:
    for watch in watches:
        watch.state["active"] = False
        watch.persist()
    for lock in locks:
        lock.close()
