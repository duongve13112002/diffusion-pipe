"""A DataLoader worker that is stuck (a volume that stopped answering, a deadlock) used to be silent: the GPUs that wait for
its batch stand at 0%, all others at 100% without doing anything, and nothing says why. Here the wait gets a report, and
the worker does not outlive the training process, whose GPU memory it would keep."""

import ctypes
import faulthandler
import multiprocessing
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager

# Seconds a batch may take before the first report, and between the reports after it.
FIRST_REPORT = 60
NEXT_REPORT = 300
PR_SET_PDEATHSIG = 1


def end_with_parent(parent=None):
    """In a child process, as it starts: Linux ends it when the one that started it is gone, however that ended. (Linux looks
    at the thread that did: ours are started by threads that live as long as the work does.) `parent`: its process id, for a
    parent that is gone already."""
    if sys.platform == 'linux':
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        if parent is not None and os.getppid() != parent:
            os._exit(1)


def start_worker():
    """In a worker, as it starts. It looks whether the training process still lives between two batches only, so one that is
    stuck in a batch would stay for good, with the handles of the GPU it was forked with: Linux ends it instead. And it
    prints what its threads are doing when it gets SIGUSR1, even while it waits for a lock."""
    parent = multiprocessing.parent_process()
    end_with_parent(None if parent is None else parent.pid)
    if hasattr(signal, 'SIGUSR1'):
        faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)


def _state(pid):
    """The state Linux shows for a process ('D': waits for a disk or volume and cannot be killed), or '?'."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rpartition(')')[2].split()[0]
    except (OSError, IndexError):
        return '?'


def _report(workers, seconds):
    """Say on stderr that a batch is late, and have the workers print what they are doing."""
    alive = [w for w in workers if w.is_alive()]
    states = [(w.pid, _state(w.pid)) for w in alive]
    text = f'WARNING: rank {os.environ.get("RANK", 0)} has waited {seconds:.0f} s for a batch of the dataloader, and the other GPUs wait for it.'
    if states:
        text += ' Its workers: ' + ', '.join(f'{pid} (state {state})' for pid, state in states) + '.'
    if any(state == 'D' for _, state in states):
        text += ' State D: the disk or network volume does not answer.'
    text += ' What they are doing follows.' if states else ' What it is doing follows.'
    print(text, file=sys.__stderr__, flush=True)
    if not states:
        faulthandler.dump_traceback(file=sys.__stderr__, all_threads=True)
    elif hasattr(signal, 'SIGUSR1'):
        for pid, _ in states:
            try:
                os.kill(pid, signal.SIGUSR1)
            except ProcessLookupError:
                pass


@contextmanager
def watched(batches):
    """Around next(batches), the iterator of a DataLoader: reports a wait that takes long."""
    begin = time.monotonic()
    done = threading.Event()

    def watch():
        wait = FIRST_REPORT
        while not done.wait(wait):
            _report(getattr(batches, '_workers', ()), time.monotonic() - begin)
            wait = NEXT_REPORT

    threading.Thread(target=watch, daemon=True, name='data-wait').start()
    try:
        yield
    finally:
        done.set()
