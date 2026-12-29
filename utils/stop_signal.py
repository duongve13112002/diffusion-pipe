"""SIGTERM, which is how a cluster takes a machine back (a pod that is evicted or deleted, a preempted job): finish the
step, save a training checkpoint, quit.

One process of one node may be the only one told, and the save is a collective: `requested()` is asked on every rank after
every step, and is true on all of them as soon as one got the signal. The run then ends with exit code 143, as a process
ended by SIGTERM does, so that a job with a restart policy starts again (with --resume_from_checkpoint) instead of
counting as finished.

torchrun and DeepSpeed's per-node launcher pass the signal on and kill what is left after 30 seconds (not a setting); the
`deepspeed` command without a hostfile does not pass it on (README, "Stopping a run").
A save that takes longer is cut off, which leaves the checkpoint before it as the one to resume from. For those there is
the `save_quit` and `save_restart` files (utils/saver.py), which no launcher knows about."""

import atexit
import multiprocessing
import multiprocessing.process
import multiprocessing.util
import os
import signal
import threading
import time

import torch
import torch.multiprocessing

EXIT_CODE = 128 + signal.SIGTERM
LAUNCHER_KILLS_AFTER = 30
# How long a DataLoader worker outlives its own SIGTERM, so that the step under way gets its data.
WORKER_GRACE_SECONDS = 60

_received = False
_pid = None


def _on_sigterm(signum, frame):
    global _received
    if os.getpid() != _pid:
        # A process forked from the training process, which has nothing to save.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    if not _received:
        _received = True
        try:
            # Not print: the signal may have interrupted one, and Python's buffered output does not nest.
            os.write(2, (f'SIGTERM: rank {os.environ.get("RANK", 0)} finishes this step, saves a training checkpoint and quits. The '
                         f'launcher kills it after {LAUNCHER_KILLS_AFTER} s; create the file save_quit in the run directory '
                         'instead when a save takes longer.\n').encode())
        except OSError:
            # The connection the launcher came over is closed: nothing printed from here on may stop the save.
            nowhere = os.open(os.devnull, os.O_WRONLY)
            os.dup2(nowhere, 1)
            os.dup2(nowhere, 2)


def _protect_shared_memory():
    """With PyTorch's file_system sharing (train.py's choice), a helper process holds the memory the DataLoader's tensors
    are in. The launcher signals it too, and a process whose helper is gone aborts at the next tensor it frees. Start it
    now, ignoring SIGTERM, which it inherits; it leaves by itself when the last process using it does."""
    if torch.multiprocessing.get_sharing_strategy() != 'file_system':
        return
    before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        torch.zeros(1).share_memory_()
    finally:
        signal.signal(signal.SIGTERM, before)


def install():
    """From here on SIGTERM no longer ends this process at once. Only for a loop that asks requested()."""
    global _received, _pid
    if threading.current_thread() is not threading.main_thread():
        return
    _received, _pid = False, os.getpid()
    _protect_shared_memory()
    signal.signal(signal.SIGTERM, _on_sigterm)


def uninstall():
    """SIGTERM ends the process at once again."""
    global _received, _pid
    if _pid == os.getpid():
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _received, _pid = False, None


def received():
    """Whether this very process got the signal. Not a collective: Saver.agree() tells the others."""
    return _received


def requested():
    """Whether any rank got the signal. A collective when it was installed; False without one when it was not."""
    if _pid is None:
        return False
    from utils.common import max_over_ranks
    return bool(max_over_ranks([_received])[0])


def let_worker_finish(worker_id=None):
    """worker_init_fn of the training DataLoader. The launcher sends SIGTERM to the workers as well, and before the
    training process; a worker that left at once would fail the step the training process is about to finish. It leaves at
    the second one, and at SIGALRM: _dismiss_workers."""
    def leave(signum, frame):
        os._exit(0)

    def later(signum, frame):
        signal.signal(signal.SIGTERM, leave)
        signal.alarm(WORKER_GRACE_SECONDS)

    if hasattr(signal, 'SIGALRM'):
        _protect_shared_memory()
        signal.signal(signal.SIGALRM, leave)
        signal.signal(signal.SIGTERM, later)


def _dismiss_workers():
    """As this process exits, multiprocessing sends its workers SIGTERM and waits for them, without a limit. Those of
    let_worker_finish would take it for the launcher's and stay for WORKER_GRACE_SECONDS, and one that is stuck in a call
    never answers: it is killed. One that waits for a volume cannot even be killed, and is left to it."""
    uninstall()
    children = [child for child in multiprocessing.active_children() if child.daemon]
    if not children or not hasattr(signal, 'SIGALRM'):
        return
    # PyTorch's handler raises for a worker that ends by a signal, as one does that has not begun its work yet.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    for child in children:
        os.kill(child.pid, signal.SIGALRM)
    for seconds, last in ((2, False), (5, True)):
        end = time.monotonic() + seconds
        for child in children:
            child.join(max(0, end - time.monotonic()))
        children = [child for child in children if child.is_alive()]
        for child in children:
            if last:
                multiprocessing.process._children.discard(child)
            else:
                child.kill()


# Runs before multiprocessing's own exit function, which was registered first.
atexit.register(_dismiss_workers)
