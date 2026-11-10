"""Small, gold-free diagnostics for bounded parser processes."""
import os
import pathlib
import resource
import sys
import traceback


def snapshot():
    result = {"pid": os.getpid(), "torch_imported": "torch" in sys.modules,
              "rlimit_as": list(resource.getrlimit(resource.RLIMIT_AS))}
    if sys.platform.startswith("linux"):
        for line in pathlib.Path('/proc/self/status').read_text().splitlines():
            if line.startswith(('VmSize:', 'VmRSS:', 'VmPeak:')):
                key, value = line.split(':', 1)
                result[key] = value.strip()
        for name in ('memory.events', 'memory.current', 'memory.max'):
            path = pathlib.Path('/sys/fs/cgroup') / name
            if path.is_file():
                result[name] = path.read_text().strip()
    return result


def failure(before):
    return {"before_limit": before, "after_limit": snapshot(),
            "traceback": traceback.format_exc(limit=8)}
