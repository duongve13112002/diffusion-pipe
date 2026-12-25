"""train.py startup: a CPU share per GPU process, and an unwritable output_dir caught up front."""

import os
import subprocess
import sys

import pytest
import torch

from utils import common


def cgroup(tmp_path, v2=None, v1=None):
    root = tmp_path / 'cgroup'
    root.mkdir()
    if v2 is not None:
        (root / 'cpu.max').write_text(v2)
    if v1 is not None:
        (root / 'cpu').mkdir()
        (root / 'cpu' / 'cpu.cfs_quota_us').write_text(str(v1[0]))
        (root / 'cpu' / 'cpu.cfs_period_us').write_text(str(v1[1]))
    return root


@pytest.fixture
def host_cpus(monkeypatch):
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(224)), raising=False)


@pytest.mark.parametrize('v2,v1,expected', [
    (None, None, 224),                    # no cgroup files
    ('max 100000\n', None, 224),          # v2, no limit
    ('3200000 100000\n', None, 32),       # v2, 32-CPU limit
    ('150000 100000\n', None, 1),         # v2, 1.5 CPUs
    (None, (-1, 100000), 224),            # v1, no limit
    (None, (6400000, 100000), 64),        # v1, 64-CPU limit
])
def test_usable_cpu_count_honours_the_container_limit(tmp_path, host_cpus, v2, v1, expected):
    assert common.usable_cpu_count(cgroup(tmp_path, v2, v1)) == expected


@pytest.fixture
def restore_threads(monkeypatch):
    monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


def test_each_gpu_process_gets_its_share(tmp_path, host_cpus, restore_threads):
    assert common.limit_cpu_threads(8, cgroup(tmp_path, '3200000 100000')) == 4
    assert torch.get_num_threads() == 4 and os.environ['OMP_NUM_THREADS'] == '4'


@pytest.mark.parametrize('own,parents,limit,expected', [
    (224, 224, None, 28),  # not bound: eight processes share all of them
    (28, 224, None, 28),   # each process bound to its own 28
    (112, 224, None, 28),  # four processes bound to each half
    (28, 28, None, 3),     # a container of 28 CPUs
    (28, 224, 64, 8),      # bound, in a container with a limit on the time
    (224, 1, None, 28),    # a launcher bound to one CPU itself
    (28, None, None, 3)])  # the parent cannot be read
def test_cpus_that_the_launcher_has_divided_are_not_divided_again(own, parents, limit, expected, tmp_path, monkeypatch):
    def affinity(pid):
        if pid and parents is None:
            raise ProcessLookupError
        return set(range(parents if pid else own))
    monkeypatch.setattr(os, 'sched_getaffinity', affinity, raising=False)
    monkeypatch.setattr(common, '_processes_on', lambda cpus: 8 * len(cpus) // 224)
    assert common.cpus_per_process(8, cgroup(tmp_path, limit and f'{limit}00000 100000')) == expected


BOUND = """
import os, sys, time
from pathlib import Path
from utils import common
os.sched_setaffinity(0, eval(sys.argv[1]))
Path(sys.argv[2], str(os.getpid())).touch()
while len(os.listdir(sys.argv[2])) < 2:
    time.sleep(0.05)
print('SHARE', common.cpus_per_process(2, Path('/none')), flush=True)
sys.stdin.read()
"""


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason='needs four CPUs')
@pytest.mark.parametrize('apart', [True, False])
def test_processes_bound_to_the_same_few_cpus_share_them(tmp_path, apart):
    """What a cluster does that gives a job a part of the node: the launcher sees all of it."""
    cpus = sorted(os.sched_getaffinity(0))[:4]
    sets = [set(cpus[:2]), set(cpus[2:] if apart else cpus[:2])]
    processes = [subprocess.Popen([sys.executable, '-c', BOUND, str(own), str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                 for own in sets]
    try:
        assert [int(next(line for line in process.stdout if line.startswith('SHARE')).split()[1]) for process in processes] == ([2, 2] if apart else [1, 1])
    finally:
        for process in processes:
            process.communicate('')


def test_never_below_one_thread(tmp_path, host_cpus, restore_threads):
    assert common.limit_cpu_threads(8, cgroup(tmp_path, '200000 100000')) == 1


def test_omp_num_threads_set_by_the_user_wins(tmp_path, host_cpus, restore_threads, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    before = torch.get_num_threads()
    assert common.limit_cpu_threads(8, cgroup(tmp_path, '3200000 100000')) is None
    assert torch.get_num_threads() == before and os.environ['OMP_NUM_THREADS'] == '12'


def test_output_dir_is_created(tmp_path):
    common.ensure_writable_dir(tmp_path / 'runs' / 'iris', 'output_dir')
    assert (tmp_path / 'runs' / 'iris').is_dir()


@pytest.mark.skipif(os.geteuid() == 0, reason='root can write anywhere')
def test_unwritable_output_dir_stops_with_the_setting_named(tmp_path):
    locked = tmp_path / 'locked'
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(SystemExit, match="output_dir = .*locked/runs.*cannot be created"):
            common.ensure_writable_dir(locked / 'runs', 'output_dir')
    finally:
        locked.chmod(0o700)


def test_output_dir_that_cannot_be_created_stops_with_the_setting_named(tmp_path):
    blocker = tmp_path / 'file'
    blocker.write_text('')
    with pytest.raises(SystemExit, match="output_dir = .*file/runs.*cannot be created"):
        common.ensure_writable_dir(blocker / 'runs', 'output_dir')
