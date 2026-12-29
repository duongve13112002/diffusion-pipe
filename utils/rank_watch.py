"""One process that fails ends the whole run, on every node, and says why everywhere.

A launcher stops the processes of its own node only, and DeepSpeed's stops them one after the other, up to 30 seconds each
when they wait for another GPU. The other nodes heard nothing: they waited in their next collective until it timed out, with
their GPUs at 100% and no message. Here the process that fails leaves its error in the rendezvous store, a thread in every
process looks for one, and each ends by itself. The threads also tell the store that their processes live, for those that end
without a word (killed for memory, a machine that is gone)."""

import atexit
import contextlib
import os
import signal
import socket
import sys
import threading
import time
import traceback
from datetime import timedelta

import torch

# Seconds between two looks at the store.
POLL = 2
# Seconds between two signs of life, and how long one may be missing. Long: a call that keeps Python's lock stops the thread. The
# processes of a machine give each other's sign as well, so it is the machine that has to fall silent.
BEAT = 10
SILENCE = 600
# The same for a process that is in long_call().
SILENCE_IN_CALL = 4 * 3600
# Seconds the store may be out of reach. It lives in global rank 0's process (torchrun: in its first launcher). Once its
# machine answers that nobody listens there, that process has ended, and there is little to wait for.
STORE_LOST = 180
STORE_GONE = 10
# Minutes a collective may wait for the slowest process, for every process group: loading and saving a model on a slow volume
# take longer than PyTorch's 10. A process that has failed is no reason to wait, see above.
COLLECTIVE_MINUTES = 30
# Seconds a process gets to end by itself, with its own messages, once the run has failed.
GRACE = 15

_watch = None


def collective_timeout(environ=None):
    """COLLECTIVE_MINUTES, or DEEPSPEED_TIMEOUT when it is set, for the default process group and every one made after it
    (DeepSpeed gives its groups none, and they would have PyTorch's)."""
    minutes = int((os.environ if environ is None else environ).get('DEEPSPEED_TIMEOUT') or COLLECTIVE_MINUTES)
    c10d = torch.distributed.distributed_c10d
    c10d.default_pg_timeout = c10d.default_pg_nccl_timeout = timedelta(minutes=minutes)
    return c10d.default_pg_timeout


def _address(store):
    """(host, port) of the server behind a store, or None."""
    while hasattr(store, 'underlying_store'):
        store = store.underlying_store
    return (store.host, store.port) if isinstance(store, torch.distributed.TCPStore) else None


def _own_client(store, address):
    """A connection of our own to the store: a call that waits in the shared one (a process group being made) holds up all
    others. The one given for a store that is no server."""
    if address is not None:
        store = torch.distributed.TCPStore(*address, None, False, timeout=timedelta(seconds=30), wait_for_workers=False)
    # torchrun keeps its store when it starts the processes again.
    return torch.distributed.PrefixStore(f'rank_watch{os.environ.get("TORCHELASTIC_RESTART_COUNT", "")}', store)


def _nobody_listens(address):
    try:
        socket.create_connection(address, timeout=5).close()
    except ConnectionRefusedError:
        return True
    except OSError:
        pass
    return False


def _end_children():
    """End the Python processes this one started (dataloader and caching workers): os._exit leaves them behind, with the GPU
    they were forked with."""
    import psutil
    me = psutil.Process()
    command = me.cmdline()
    for child in me.children(recursive=True):
        try:
            # Those forked or spawned by multiprocessing. Its helpers and wandb's finish by themselves once this process is gone.
            if (line := child.cmdline()) == command or any('spawn_main' in part for part in line):
                child.kill()
        except (psutil.Error, OSError):
            pass


def _started(pid):
    """When a process of this machine began, in the kernel's ticks, or None once it has ended."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            fields = f.read().rpartition(')')[2].split()
    except OSError:
        return None
    return None if fields[0] in 'ZX' else fields[19]


class _Watch:
    def __init__(self, store, rank, world):
        self.pid, self.address = os.getpid(), _address(store)
        self.store, self.rank, self.world = _own_client(store, self.address), rank, world
        self.name = f'global rank {rank} on {socket.gethostname()}'
        # The processes of this machine: {rank: (pid, when it began)}, read from the list each one adds itself to.
        self.machine, self.read, self.here = f'machine_{socket.gethostname()}_', 0, {}
        self.store.set(f'{self.machine}{self.store.add(self.machine, 1)}', f'{rank} {os.getpid()} {_started(os.getpid())}')
        self.stopped = threading.Event()
        self.failed = False
        self.thread = threading.Thread(target=self.run, daemon=True, name='rank-watch')
        self.thread.start()

    def fail(self, message):
        """Tell all processes that the run has failed; the first message stays, and is printed here if it is another's: what this
        process fails with is then often only that the other one is gone."""
        self.failed = True
        try:
            message = message.encode()[:4000]
            first = self.store.compare_set('failed', '', message)
            if first != message:
                os.write(2, f'\n{self.name} fails after another: the run has failed: {first.decode(errors="replace")}\n'.encode())
        except Exception:  # noqa: BLE001
            pass  # the others find the store gone

    def end(self):
        """This process ends as it should."""
        self.stopped.set()
        try:
            self.store.set(f'done{self.rank}', '1')
        except Exception:  # noqa: BLE001
            pass  # rank 0 has ended before

    def look_at_this_machine(self):
        """A process of this machine that has ended without saying that it would: killed, by the kernel for memory or by the
        launcher."""
        while self.read < self.store.add(self.machine, 0) and self.store.check([f'{self.machine}{self.read + 1}']):
            self.read += 1
            rank, pid, began = self.store.get(f'{self.machine}{self.read}').decode().split()
            # Not one of another machine with the same name.
            if int(rank) != self.rank and _started(pid) == began:
                self.here[int(rank)] = (pid, began)
        for rank, (pid, began) in list(self.here.items()):
            if _started(pid) != began:
                del self.here[rank]
                if not self.store.check([f'done{rank}']):
                    self.store.compare_set('failed', '', f'global rank {rank} on {socket.gethostname()} was killed, by the launcher or '
                                           'for memory (dmesg shows the latter)')

    def run(self):
        reached = seen_at = time.monotonic()
        gone_since = None
        beat_at, seen = -BEAT, None
        # Everyone looks after the next one, so the work does not grow with their number.
        other = (self.rank + 1) % self.world
        while not self.stopped.wait(POLL):
            now = time.monotonic()
            try:
                if self.store.check(['failed']):
                    self.leave(self.store.get('failed').decode(errors='replace'))
                    return
                self.look_at_this_machine()
                if now - beat_at >= BEAT:
                    for rank in (self.rank, *self.here):
                        self.store.add(f'alive{rank}', 1)
                    count = self.store.add(f'alive{other}', 0)
                    if count != seen:
                        seen, seen_at = count, now
                    elif now - seen_at > (SILENCE_IN_CALL if self.store.check([f'in_call{other}']) else SILENCE):
                        self.store.compare_set('failed', '', (
                            f'global rank {other} ended {now - seen_at:.0f} s ago and others still run: see its log'
                            if self.store.check([f'done{other}']) else
                            f'global rank {other} has given no sign of life for {now - seen_at:.0f} s: it hangs, was killed or its machine is gone'))
                    beat_at = now
                reached, gone_since = time.monotonic(), None
            except Exception as error:  # noqa: BLE001
                now = time.monotonic()
                gone = self.address is not None and _nobody_listens(self.address)
                gone_since = (gone_since or now) if gone else None
                if now - reached > STORE_LOST or gone and now - gone_since > STORE_GONE:
                    self.leave(f'the rendezvous store at {self.address} is out of reach: ' + (
                        'the process of global rank 0, which keeps it, has ended' if gone else
                        f'its machine is gone, or the network is down ({type(error).__name__})') + '. See the log of global rank 0')
                    return
                if not gone and self.address is not None:
                    try:
                        # A connection that broke does not come back by itself.
                        self.store = _own_client(None, self.address)
                    except Exception:  # noqa: BLE001
                        pass

    def leave(self, reason):
        if self.stopped.wait(GRACE):
            return
        try:
            os.write(2, f'\n{self.name} stops, because the run has failed: {reason}\n'.encode())
        except OSError:
            pass
        try:
            _end_children()
        finally:
            os._exit(1)


def start():
    """After the process group was made, in the main thread. Nothing for a single process."""
    global _watch
    distributed = torch.distributed
    if _watch is not None or not distributed.is_initialized() or distributed.get_world_size() == 1:
        return
    _watch = _Watch(distributed.distributed_c10d._get_default_store(), distributed.get_rank(), distributed.get_world_size())
    before = sys.excepthook

    def hook(kind, error, trace):
        before(kind, error, trace)
        failed(describe(error))

    sys.excepthook = hook
    atexit.register(stop)


def running():
    """Whether this process watches the others and is watched. Not one forked from it."""
    return _watch is not None and not _watch.failed and not _watch.stopped.is_set() and _watch.pid == os.getpid()


def failed(reason):
    """This process has failed and is about to end."""
    if not running():
        return
    _watch.fail(f'{_watch.name}: {reason}')
    if threading.current_thread() is threading.main_thread() and hasattr(signal, 'SIGALRM'):
        # Whatever the end of this process waits for (a worker, a collective), Linux ends it then.
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(4 * GRACE)
    # The store may end with this process or with its launcher's others: first let everyone read it.
    time.sleep(2 * POLL)


@contextlib.contextmanager
def long_call():
    """Around a call that may keep Python's lock for minutes: safetensors before 0.8 does while it writes a file, which takes that
    long for a large model on a slow volume."""
    watch, key = _watch if running() else None, None
    try:
        if watch is not None:
            watch.store.set(key := f'in_call{watch.rank}', '1')
    except Exception:  # noqa: BLE001
        pass  # the thread deals with a store that is out of reach
    try:
        yield
    finally:
        try:
            if key is not None:
                watch.store.delete_key(key)
        except Exception:  # noqa: BLE001
            pass


def stop():
    """The run ends as it should: the processes do not end in the same moment, and rank 0 takes the store with it."""
    if running():
        _watch.end()


def describe(error):
    if isinstance(error, KeyboardInterrupt):
        return 'stopped with Ctrl+C'
    return ''.join(traceback.format_exception_only(type(error), error)).strip()


@contextlib.contextmanager
def watching():
    """start() for a trainer that takes its process group down itself: says how it ended before that."""
    start()
    try:
        yield
    except SystemExit as error:
        # With a text it is an error message, with a number the end the trainer chose.
        failed(error.code) if isinstance(error.code, str) else stop()
        raise
    except BaseException as error:
        if running():
            # Before anything that may keep it from being printed at the end.
            traceback.print_exc()
            failed(describe(error))
        raise
    stop()
