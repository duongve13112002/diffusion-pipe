"""What goes wrong while datasets are cached on several GPUs and nodes: a worker that is killed, a node with fewer GPUs, a
rank that reads a cache with other settings, a volume that is not shared, a parent that is gone."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import datasets
import pytest
import torch

from utils import common, dataset as dataset_util
from utils.cache import Cache

ROOT = Path(__file__).resolve().parents[1]


def rows(fingerprint, count=20):
    data = datasets.Dataset.from_dict({'a': list(range(count))})
    data._fingerprint = fingerprint
    return data


def encode(batch, rank):
    return {'latents': torch.ones(len(batch['a']), 4)}


def test_a_killed_worker_fails_the_caching(tmp_path, monkeypatch):
    """Its batch is lost and the pool waits for it for ever."""
    monkeypatch.setattr(dataset_util, 'NUM_PROC', 2)
    monkeypatch.setattr(dataset_util, 'POOL_POLL_SECONDS', 0.5)
    pids = tmp_path / 'pids'
    pids.mkdir()

    def killed(batch, rank):
        (pids / str(os.getpid())).touch()
        if batch['a'][0] == 5:
            os.kill(os.getpid(), signal.SIGKILL)
        return encode(batch, rank)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match='exit code -9: it was killed.*map_num_proc \\(2 workers'):
        dataset_util._map_and_cache(rows('x'), killed, tmp_path / 'cache')
    assert time.monotonic() - started < 30
    time.sleep(0.5)
    assert not [p.name for p in pids.iterdir() if (state := process_state(p.name)) and state != 'Z']


def process_state(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()[0]
    except OSError:
        return None


def test_a_pool_without_trouble_gives_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_util, 'NUM_PROC', 2)
    monkeypatch.setattr(dataset_util, 'POOL_POLL_SECONDS', 0.05)

    def slow(batch, rank):
        time.sleep(0.1)
        return encode(batch, rank)
    assert len(dataset_util._map_and_cache(rows('x', 8), slow, tmp_path)) == 8


def test_loading_never_deletes_a_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_util, 'NUM_PROC', 1)
    dataset_util._map_and_cache(rows('node0'), encode, tmp_path, identity='vae')
    before = {p.name: p.stat().st_size for p in tmp_path.iterdir()}
    with pytest.raises(RuntimeError, match='has fingerprint \\w+, not \\w+.*left as it is'):
        dataset_util._map_and_cache(rows('node1'), None, tmp_path, identity='vae')
    with pytest.raises(RuntimeError, match='was built by.*left as it is'):
        dataset_util._map_and_cache(rows('node0'), None, tmp_path, identity='other')
    assert {p.name: p.stat().st_size for p in tmp_path.iterdir()} == before
    assert len(dataset_util._map_and_cache(rows('node0'), None, tmp_path, identity='vae')) == 20


def test_a_cache_that_is_not_there_is_named_and_not_made(tmp_path):
    with pytest.raises(RuntimeError, match=f'{socket.gethostname()} does not see the cache .*missing.*volume they share'):
        Cache(tmp_path / 'missing', 'x', load_only=True)
    assert not (tmp_path / 'missing').exists()


def test_metadata_that_is_not_there_is_not_computed_by_the_ranks_that_load(tmp_path):
    directory = dataset_util.DirectoryDataset.__new__(dataset_util.DirectoryDataset)
    directory.reuse_metadata_cache = False
    directory.path, directory.cache_dir = 'images', tmp_path
    directory.grouping_keys_json_file = tmp_path / 'grouping_keys.json'
    with pytest.raises(RuntimeError, match='does not see the metadata cached for images'):
        directory.cache_metadata(trust_cache=True, load_only=True)


def test_the_processes_of_the_caching_end_with_the_one_that_started_them(tmp_path):
    """The training process is killed while a worker of its caching process is in the middle of a row."""
    program = f"""
import os, time
from pathlib import Path
import multiprocess as mp
from utils import dataset
folder = Path({str(tmp_path)!r})
def note(name):
    (folder / f'{{name}}.{{os.getpid()}}').touch()
def work(x):
    note('worker')
    time.sleep(300)
def caching(datasets, *args):
    note('caching')
    manager = dataset._start_manager()
    (folder / f'manager.{{manager._process.pid}}').touch()
    numbers = manager.Queue()
    for number in range(2):
        numbers.put(number)
    pool = mp.Pool(2, dataset._start_map_worker, (numbers, os.getpid()))
    pool.map(work, range(2))
dataset._cache_datasets = caching
manager = dataset._start_manager()
(folder / f'manager.{{manager._process.pid}}').touch()
mp.Process(target=dataset._cache_fn, args=([], manager.Queue(), None, 0, False, False, 1)).start()
while len(list(folder.glob('worker.*'))) < 2:
    time.sleep(0.1)
(folder / 'ready').touch()
time.sleep(300)
"""
    process = subprocess.Popen([sys.executable, '-c', program], cwd=ROOT)
    try:
        end = time.monotonic() + 60
        while not (tmp_path / 'ready').exists():
            assert process.poll() is None and time.monotonic() < end
            time.sleep(0.1)
        pids = [p.name.split('.') for p in tmp_path.iterdir() if '.' in p.name]
        assert sorted(name for name, _ in pids) == ['caching', 'manager', 'manager', 'worker', 'worker']
        assert all(process_state(pid) for _, pid in pids)
    finally:
        process.kill()
        process.wait()
    end = time.monotonic() + 10
    while (left := [name for name, pid in pids if process_state(pid) not in (None, 'Z')]) and time.monotonic() < end:
        time.sleep(0.1)
    assert not left


def test_a_task_that_takes_long_is_told(monkeypatch, capfd):
    from datetime import timedelta
    liveness = dataset_util._Liveness.__new__(dataset_util._Liveness)
    liveness.reported = liveness.task_since = None
    monkeypatch.setattr(dataset_util.dist, 'get_rank', lambda: 5)
    monkeypatch.setattr(dataset_util, 'CACHING_SILENCE', timedelta(seconds=100))
    monkeypatch.setattr(sys, '__stderr__', sys.stderr)
    monkeypatch.setattr(dataset_util.faulthandler, 'dump_traceback', lambda **kwargs: print('the stacks', file=sys.stderr))
    now = time.monotonic()
    liveness._report_slow_task()
    liveness.task_since = now - 90
    liveness._report_slow_task()
    assert not capfd.readouterr().err
    liveness.task_since = now - 180
    liveness._report_slow_task()
    liveness._report_slow_task()
    err = capfd.readouterr().err
    assert err.count('global rank 5') == 1 and 'for 3 minutes' in err and 'the stacks' in err


RANKS = """
import deepspeed, os, time, torch.distributed as dist
from datetime import timedelta
from utils import common
rank = int(os.environ['RANK'])
deepspeed.init_distributed('gloo', auto_mpi_discovery=False, timeout=timedelta(seconds=15))
{body}
dist.barrier()
"""


def run_ranks(body, layout):
    """`layout`: (LOCAL_RANK, LOCAL_SIZE) of every rank."""
    with socket.socket() as s:
        s.bind(('localhost', 0))
        port = s.getsockname()[1]
    processes = [subprocess.Popen([sys.executable, '-c', RANKS.format(body=body)], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,
                                  env={**os.environ, 'RANK': str(r), 'WORLD_SIZE': str(len(layout)), 'LOCAL_RANK': str(local),
                                       'LOCAL_SIZE': str(size), 'MASTER_ADDR': 'localhost', 'MASTER_PORT': str(port)})
                 for r, (local, size) in enumerate(layout)]
    return [(p.communicate(timeout=90)[0], p.returncode) for p in processes]


def test_nodes_with_different_numbers_of_gpus_take_turns(tmp_path):
    results = run_ranks(f"""
with common.one_at_a_time():
    with open({str(tmp_path / 'log')!r}, 'a') as f:
        f.write(os.environ['LOCAL_RANK'])
""", [(0, 2), (1, 2), (0, 1)])
    assert [code for _, code in results] == [0, 0, 0], results
    assert (tmp_path / 'log').read_text() == '001'


def test_the_first_rank_of_every_node_goes_first_also_when_it_fails(tmp_path):
    results = run_ranks(f"""
with open({str(tmp_path / 'log')!r}, 'a') as f:
    try:
        with common.zero_first():
            time.sleep(0 if int(os.environ['LOCAL_RANK']) else 1)
            f.write(os.environ['LOCAL_RANK']); f.flush()
            if rank == 0:
                raise OSError('no download')
    except OSError:
        pass
""", [(0, 2), (1, 2), (0, 2), (1, 2)])
    assert [code for _, code in results] == [0] * 4, results
    assert (tmp_path / 'log').read_text() == '0011'
