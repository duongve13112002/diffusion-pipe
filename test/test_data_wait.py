"""A DataLoader worker that is stuck in a batch: the run says so and where, and the worker ends with the run."""

import os
import re
import signal
import subprocess
import sys
import threading
import time

import pytest

from utils import data_wait

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='signals and /proc of Linux')

RUN = '''
import sys, threading, time
sys.path[:0] = [{root!r}, {root!r} + '/test']
import conftest
from utils import data_wait, dataset
data_wait.FIRST_REPORT, data_wait.NEXT_REPORT = 1, 1

class Rows:
    def __len__(self):
        return 2

    def __getitem__(self, index):
        if index == 0:
            return index
        self.stuck_in_this_batch()

    def stuck_in_this_batch(self):
        lock = threading.Lock()
        lock.acquire()
        lock.acquire()

loader = object.__new__(dataset.PipelineDataLoader)
loader.dataset, loader.pin_memory, loader.num_dataloader_workers = Rows(), False, {workers}
loader._create_dataloader()
batches = loader._batches()
assert next(batches) == 0
print('WORKERS', *[w.pid for w in __import__('multiprocessing').active_children()], flush=True)
next(batches)
'''


@pytest.fixture
def run(tmp_path):
    """Starts a run that gets stuck in its second batch; gives (process, pids of its workers, its stderr so far)."""
    started = []

    def start(workers):
        log = open(tmp_path / 'stderr', 'w')
        process = subprocess.Popen([sys.executable, '-c', RUN.format(root=ROOT, workers=workers)], cwd=ROOT, text=True,
                                   stdout=subprocess.PIPE, stderr=log, env={**os.environ, 'RANK': '7'})
        started.append(process)
        for line in process.stdout:
            if line.startswith('WORKERS'):
                pids = [int(pid) for pid in line.split()[1:]]
                started.extend(pids)
                return process, pids, (tmp_path / 'stderr').read_text
        raise AssertionError((tmp_path / 'stderr').read_text())

    yield start
    for process in started:
        try:
            os.kill(getattr(process, 'pid', process), signal.SIGKILL)
        except ProcessLookupError:
            pass


def wait_until(condition, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.1)
    return False


def test_a_stuck_worker_ends_with_the_run(run):
    process, (worker,), _ = run(1)
    assert data_wait._state(worker) not in 'Z?'
    process.kill()
    process.wait()
    # 'Z': dead, and not yet collected by the container's first process.
    assert wait_until(lambda: data_wait._state(worker) in 'Z?')


def test_a_late_batch_is_reported_with_what_the_worker_does(run):
    _, (worker,), stderr = run(1)
    assert wait_until(lambda: stderr().count('in stuck_in_this_batch') >= 2), stderr()
    text = stderr()
    assert re.search(rf'rank 7 has waited [1-9]\d* s .*{worker} \(state S\)', text)
    assert 'volume does not answer' not in text
    assert data_wait._state(worker) == 'S'  # the report did not end it


def test_without_workers_the_run_shows_what_it_does_itself(run):
    _, workers, stderr = run(0)
    assert workers == []
    assert wait_until(lambda: 'in stuck_in_this_batch' in stderr()), stderr()
    assert 'What it is doing follows' in stderr()


def test_a_worker_that_waits_for_the_volume_is_named(monkeypatch, capfd):
    class Worker:
        pid = os.getpid()

        def is_alive(self):
            return True

    signals = []
    monkeypatch.setattr(data_wait, '_state', lambda pid: 'D')
    monkeypatch.setattr(os, 'kill', lambda *args: signals.append(args))
    data_wait._report([Worker()], 61)
    assert 'network volume does not answer' in capfd.readouterr().err
    assert signals == [(os.getpid(), signal.SIGUSR1)]


def test_a_batch_in_time_is_not_reported(monkeypatch):
    reports = []
    monkeypatch.setattr(data_wait, 'FIRST_REPORT', 0.2)
    monkeypatch.setattr(data_wait, '_report', lambda *args: reports.append(args))
    for error in (None, ValueError):
        try:
            with data_wait.watched(iter(())):
                if error is not None:
                    raise error
        except ValueError:
            pass
    assert wait_until(lambda: not any(t.name == 'data-wait' for t in threading.enumerate()), 5)
    assert reports == []
