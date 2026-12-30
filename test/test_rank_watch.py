"""A process that fails, is killed or gets Ctrl+C ends the whole run with its reason on every rank (utils/rank_watch.py); one
that ends as it should does not. Real processes, as torchrun starts them, without a launcher that would end them."""

import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = """
import ctypes, os, signal, sys, time
import torch.distributed as dist
from utils import rank_watch
{settings}
rank = int(os.environ['RANK'])
dist.init_process_group('gloo', timeout=rank_watch.collective_timeout())
rank_watch.start()
print('up', flush=True)
def stuck():
    # In C, where Python runs no signal handler, as in a wait for the GPU.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ctypes.CDLL(None).sleep(300)
{body}
"""
FAST = "rank_watch.POLL, rank_watch.BEAT, rank_watch.GRACE, rank_watch.STORE_GONE = 0.2, 0.4, 1, 1"


def launch(body, settings=FAST, world=3, env=()):
    with socket.socket() as s:
        s.bind(('localhost', 0))
        port = s.getsockname()[1]
    program = PROGRAM.format(body=body, settings=settings)
    return [subprocess.Popen([sys.executable, '-c', program], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, 'RANK': str(r), 'WORLD_SIZE': str(world), 'LOCAL_RANK': str(r), 'MASTER_ADDR': 'localhost',
                                  'MASTER_PORT': str(port), 'OMP_NUM_THREADS': '1', **dict(env)})
            for r in range(world)]


def finish(processes, seconds=60):
    """(exit code, output) of every process, none of which may take longer."""
    end = time.monotonic() + seconds
    try:
        return [(p.communicate(timeout=max(1, end - time.monotonic()))[0], p.returncode)[::-1] for p in processes]
    finally:
        for p in processes:
            p.kill()


def wait_until_up(processes):
    for p in processes:
        while 'up' not in (line := p.stdout.readline()):
            assert line, 'ended before it was up'


@pytest.mark.parametrize('culprit', [0, 1])
def test_an_error_on_one_rank_ends_the_ranks_that_are_stuck(culprit):
    results = finish(launch(f"""
if rank == {culprit}:
    time.sleep(1)
    raise ValueError('the disk is full')
stuck()
"""))
    assert all(code not in (0, None) for code, _ in results)
    assert 'Traceback' in results[culprit][1]
    for rank, (_, out) in enumerate(results):
        if rank != culprit:
            assert f'the run has failed: global rank {culprit} on ' in out and 'ValueError: the disk is full' in out


def test_a_rank_that_fails_because_of_another_says_which_one():
    results = finish(launch("""
if rank == 1:
    time.sleep(1)
    raise ValueError('the disk is full')
while not rank_watch._watch.store.check(['failed']):
    time.sleep(0.01)
raise RuntimeError('Connection closed by peer')
"""))
    for rank, (code, out) in enumerate(results):
        assert code not in (0, None)
        assert ('fails after another: the run has failed: global rank 1 on ' in out) == (rank != 1)


@pytest.mark.parametrize('victim', [0, 1])
def test_a_killed_rank_ends_the_others(victim):
    processes = launch('stuck()')
    wait_until_up(processes)
    time.sleep(1.5)
    processes[victim].kill()
    for rank, (code, out) in enumerate(finish(processes, 90)):
        if rank != victim:
            assert code == 1
            assert ('global rank 0, which keeps it, has ended' if victim == 0 else f'global rank {victim} on ') in out, out


def test_a_rank_of_another_machine_that_falls_silent_ends_the_others():
    processes = launch('stuck()', settings=FAST + "\nrank_watch.SILENCE = 3\nrank_watch.socket.gethostname = lambda: f'node{rank}'".replace(
        '{rank}', "{os.environ['RANK']}"))
    wait_until_up(processes)
    time.sleep(1.5)
    processes[2].kill()
    results = finish(processes, 40)
    assert [code for code, _ in results[:2]] == [1, 1]
    assert re.search(r'global rank 2 has given no sign of life for \d+ s', results[0][1])


@pytest.mark.parametrize('call, machines, fine', [
    ('contextlib.nullcontext()', 1, True), ('rank_watch.long_call()', 3, True), ('contextlib.nullcontext()', 3, False)],
    ids=['others of the machine see it', 'said before', 'unseen'])
def test_a_file_that_is_written_with_python_s_lock_held_is_no_silence(call, machines, fine):
    """As safetensors before 0.8 writes one: no thread of the process runs until it is done."""
    results = finish(launch(f"""
import contextlib
store = dist.distributed_c10d._get_default_store()
if rank == 1:
    with {call}:
        ctypes.PyDLL(None).sleep(9)
    assert not rank_watch._watch.store.check(['in_call1'])
    store.set('written', '1')
else:
    while not store.check(['written']):
        time.sleep(0.1)
print('goes on', flush=True)
rank_watch.stop()
time.sleep(1)
""", settings=FAST + f"\nrank_watch.SILENCE = 3\nrank_watch.socket.gethostname = lambda: f'node{{int(os.environ[\"RANK\"]) % {machines}}}'"))
    if fine:
        assert all(code == 0 and 'goes on' in out for code, out in results), results
    else:
        assert any(re.search(r'global rank 1 has given no sign of life for \d+ s', out) for _, out in results)


def test_ctrl_c_on_one_rank_ends_the_others():
    processes = launch("time.sleep(300) if rank == 1 else stuck()")
    wait_until_up(processes)
    time.sleep(1)
    processes[1].send_signal(signal.SIGINT)
    for rank, (_, out) in enumerate(finish(processes)):
        if rank != 1:
            assert 'global rank 1 on ' in out and 'stopped with Ctrl+C' in out


def test_the_end_of_a_run_is_no_failure():
    """Rank 0 leaves first and takes the store with it; the others take their time."""
    results = finish(launch("dist.barrier()\nrank_watch.stop()\ntime.sleep(4 * rank)\nsys.exit(143)"))
    assert [code for code, _ in results] == [143] * 3
    assert not any('failed' in out for _, out in results)


def test_a_rank_that_ended_early_is_no_failure_until_the_others_have_gone_on_for_long():
    results = finish(launch("time.sleep(0 if rank else 3)\nprint('done')"))
    assert [code for code, _ in results] == [0] * 3
    results = finish(launch("sys.exit('no such file') if rank == 1 else stuck()", settings=FAST + '\nrank_watch.SILENCE = 3'))
    assert results[0][0] == results[2][0] == 1
    assert re.search(r'global rank 1 ended \d+ s ago and others still run', results[0][1] + results[2][1])


def test_the_workers_end_with_the_process(tmp_path):
    results = finish(launch(f"""
import multiprocessing
def work():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(300)
if rank == 0:
    worker = multiprocessing.get_context('fork').Process(target=work, daemon=True)
    worker.start()
    open({str(tmp_path / 'pid')!r}, 'w').write(str(worker.pid))
    stuck()
time.sleep(2)
raise ValueError('over')
"""))
    assert results[0][0] == 1
    time.sleep(0.5)
    pid = (tmp_path / 'pid').read_text()
    from utils import rank_watch
    assert rank_watch._started(pid) is None


def test_watching_tells_how_a_trainer_ended():
    results = finish(launch("""
with rank_watch.watching():
    if rank == 1:
        raise SystemExit('the prompts are missing')
    stuck()
"""))
    assert 'the prompts are missing' in results[0][1]
    results = finish(launch("""
with rank_watch.watching():
    pass
print('still watched:', not rank_watch._watch.stopped.is_set())
"""))
    assert all(code == 0 and 'still watched: False' in out for code, out in results)


def test_every_group_gets_the_timeout(monkeypatch):
    from datetime import timedelta
    from torch.distributed import distributed_c10d as c10d
    from utils import rank_watch
    monkeypatch.setattr(c10d, 'default_pg_timeout', c10d.default_pg_timeout)
    monkeypatch.setattr(c10d, 'default_pg_nccl_timeout', c10d.default_pg_nccl_timeout)
    assert rank_watch.collective_timeout({}) == timedelta(minutes=30)
    # By name: a PyTorch without NCCL takes the other one for it.
    assert c10d.default_pg_nccl_timeout == timedelta(minutes=30)
    assert c10d._get_default_timeout('nccl') == c10d._get_default_timeout('gloo') == timedelta(minutes=30)
    assert rank_watch.collective_timeout({'DEEPSPEED_TIMEOUT': '5'}) == timedelta(minutes=5)


def test_a_broken_connection_is_made_again():
    """The connection of rank 1 breaks; it finds the store again and still hears of the failure."""
    results = finish(launch("""
if rank == 1:
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError('Broken pipe')
    time.sleep(1)
    rank_watch._watch.store = Broken()
    stuck()
time.sleep(3)
raise ValueError('over')
"""))
    assert 'ValueError: over' in results[1][1]


def run_python(program, seconds=60):
    return subprocess.run([sys.executable, '-c', program], cwd=ROOT, capture_output=True, text=True, timeout=seconds)


def test_a_stuck_worker_does_not_hold_up_the_exit():
    """It neither hears SIGALRM nor SIGTERM, as in a call that does not return: killed. One that cannot even be killed (it
    waits for a volume) is left behind."""
    result = run_python("""
import multiprocessing, signal, time, os
from utils import stop_signal
def work():
    for number in (signal.SIGALRM, signal.SIGTERM):
        signal.signal(number, signal.SIG_IGN)
    ready.set()
    time.sleep(300)
context = multiprocessing.get_context('fork')
ready = context.Event()
stop_signal.install()
worker = context.Process(target=work, daemon=True)
worker.start(); ready.wait()
print(worker.pid)
""", 30)
    assert result.returncode == 0, result.stderr
    from utils import rank_watch
    assert rank_watch._started(int(result.stdout.split()[-1])) is None
    started = time.monotonic()
    # Without a pipe, which the worker left behind would keep open.
    code = subprocess.call([sys.executable, '-c', """
import multiprocessing, signal, time
from utils import stop_signal
class Unkillable(multiprocessing.get_context('fork').Process):
    kill = terminate = lambda self: None
stop_signal.install()
signal.signal(signal.SIGALRM, signal.SIG_IGN)
def work():
    # multiprocessing's own exit function would send it, and then wait for the worker.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(40)
worker = Unkillable(target=work, daemon=True)
worker.start()
"""], cwd=ROOT, timeout=60)
    assert code == 0 and time.monotonic() - started < 35


def test_sigterm_is_noted_though_nobody_reads_the_output(tmp_path):
    read, write = os.pipe()
    process = subprocess.Popen([sys.executable, '-c', """
import os, signal, sys, time
from utils import stop_signal
stop_signal.install()
open(sys.argv[1], 'w').close()
while not stop_signal.received():
    time.sleep(0.05)
print('saving', flush=True)
os._exit(7)
""", str(tmp_path / 'ready')], cwd=ROOT, stdout=write, stderr=write)
    os.close(write)
    end = time.monotonic() + 60
    while not (tmp_path / 'ready').exists() and time.monotonic() < end:
        time.sleep(0.1)
    os.close(read)
    process.send_signal(signal.SIGTERM)
    assert process.wait(30) == 7


def test_signal_files_of_the_run_before_are_dropped(tmp_path, capsys):
    from utils import saver
    for name, _ in saver.SIGNAL_FILES:
        (tmp_path / name).touch()
    saver.drop_signal_files(tmp_path)
    assert not list(tmp_path.iterdir())
    assert capsys.readouterr().out.count('is ignored') == len(saver.SIGNAL_FILES)


def test_a_slow_look_for_a_signal_file_holds_up_no_step(tmp_path, monkeypatch):
    import threading
    from utils import saver
    monkeypatch.setattr(saver, 'SECONDS_BETWEEN_LOOKS', 0)
    answers, take, looks = threading.Event(), saver.take_signal_file, []

    def slow(root):
        looks.append(root)
        assert answers.wait(60)
        return take(root)
    monkeypatch.setattr(saver, 'take_signal_file', slow)
    (tmp_path / 'save_quit').touch()
    watch = saver.SignalFileWatch(tmp_path)
    began = time.monotonic()
    assert [watch.take() for _ in range(5)] == [0] * 5
    # One look, for which the steps do not wait.
    assert len(looks) == 1 and time.monotonic() - began < 10
    answers.set()
    watch.thread.join()
    assert watch.take() == 2 and watch.take() == 0 and not list(tmp_path.iterdir())


def test_a_volume_that_does_not_answer_is_no_reason_to_stop(tmp_path, monkeypatch, capsys):
    from utils import saver

    def fails(*args, **kwargs):
        raise OSError(5, 'Input/output error')
    monkeypatch.setattr(saver.Path, 'is_file', fails)
    assert saver.take_signal_file(tmp_path) == 0
    assert 'could not look for the signal file' in capsys.readouterr().out
    keeper = saver.Saver.__new__(saver.Saver)
    keeper.config, keeper.save_root = {}, tmp_path
    keeper.train_dataloader = type('Loader', (), {'epoch': 1})
    monkeypatch.setattr(saver, 'prune_all_checkpoint_kinds', fails)
    keeper.prune(3)
