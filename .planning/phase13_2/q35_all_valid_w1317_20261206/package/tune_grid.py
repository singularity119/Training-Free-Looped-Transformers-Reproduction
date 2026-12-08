"""Schedule the two batch sizes without concentrating high worker counts on one wave."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time


def waves(candidates):
    # Five options per wave keep calibration at <=30 resident model workers.
    for phase in (0,1):
        options = [(w, 1+(w+phase)%2) for w in range(4,9)]
        wave=[option for option in options if option in candidates]
        if wave:
            yield wave


@contextmanager
def loading_slot(directory, rank):
    # An extra CPU copy of each checkpoint is live until setup() moves it to CUDA.
    # Bound this transient on both single-GPU trials and eight-GPU production.
    folder=Path(directory)
    while True:
        for step in range(4):
            handle=(folder/f'load-{(rank+step)%4}.lock').open('a')
            try:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield
            finally:
                handle.close()
            return
        time.sleep(.15)


def memory_events():
    for filename in ('/sys/fs/cgroup/memory.events','/sys/fs/cgroup/memory/memory.oom_control'):
        path=Path(filename)
        if path.is_file():
            return dict(line.split() for line in path.read_text().splitlines() if len(line.split())==2)
    return {}
