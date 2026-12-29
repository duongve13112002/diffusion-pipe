"""What the machines of a run must have in common, compared at its start (utils/node_check.py), and optimizers that draw
random numbers on data-parallel copies (optimizer_factory.step_alike)."""

import os
import random
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from utils import common, node_check
from utils.isolate_rng import same_random_numbers
from utils.optimizer_factory import step_alike

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = """
import deepspeed, os, socket, sys
from utils import node_check
rank = int(os.environ['RANK'])
host = f'node{{rank // 2}}'
socket.gethostname = lambda: host
deepspeed.init_distributed('gloo', auto_mpi_discovery=False)
try:
    {body}
    print('RESULT fine')
except RuntimeError as error:
    print('RESULT', error)
"""


def on_ranks(body, world=4, program=PROGRAM):
    """What each of `world` ranks says, two to a machine."""
    with socket.socket() as s:
        s.bind(('localhost', 0))
        port = s.getsockname()[1]
    processes = [subprocess.Popen([sys.executable, '-c', program.format(body=body)], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,
                                  env={**os.environ, 'RANK': str(r), 'WORLD_SIZE': str(world), 'LOCAL_RANK': str(r % 2),
                                       'MASTER_ADDR': 'localhost', 'MASTER_PORT': str(port), 'OMP_NUM_THREADS': '1'})
                 for r in range(world)]
    outputs = [p.communicate(timeout=90)[0] for p in processes]
    assert all('RESULT' in out for out in outputs), outputs
    return outputs


def test_the_same_settings_are_fine():
    for out in on_ranks("node_check.check_settings({'a': 1, 'optimizer': {'lr': 1e-4}}, {'data.toml': {'resolutions': [512]}})"):
        assert 'RESULT fine' in out and 'WARNING: node' not in out


def test_another_setting_dataset_or_command_line_is_named_on_every_rank():
    outputs = on_ranks("node_check.check_settings({'optimizer': {'lr': 1e-4 * (1 + rank // 2)}, 'key': 'secret'}, "
                       "{'data.toml': {'directory': [{'path': '/a'}, {'path': f'/b{rank // 2}'}]}})")
    for out in outputs:
        assert 'differ from node0 (global rank 0): node1 has other settings: config optimizer.lr, data.toml directory[1].path' in out
        assert 'secret' not in out


def test_other_code_is_an_error_and_another_library_is_told():
    outputs = on_ranks("""if rank == 3:
        code = node_check.code_digests()
        node_check.code_digests = lambda: {**code, 'utils/dataset.py': 'x'}
    node_check.check_settings({}, {})""")
    assert all('node1 has other code: utils/dataset.py. Run the same commit' in out for out in outputs)
    outputs = on_ranks("""if rank > 1:
        node_check.library_versions = lambda: {**versions, 'torch': '1.0'}
    versions = {'torch': '2.0', 'dill': '1'}
    if rank < 2:
        node_check.library_versions = lambda: versions
    node_check.check_settings({}, {})""")
    assert all('RESULT fine' in out for out in outputs)
    assert 'WARNING: node1 has other library versions than node0: torch 1.0 (here 2.0)' in outputs[0]
    assert 'WARNING: node1' not in outputs[1]


def test_the_code_that_is_compared():
    digests = node_check.code_digests()
    assert {'train.py', 'utils/dataset.py', 'models/base.py'} <= digests.keys()
    assert not any(name.startswith(('submodules', 'test/')) for name in digests)


def test_folders_that_are_not_shared(tmp_path):
    """Each machine has a folder of its own under the same name: it finds nothing of what rank 0 wrote."""
    (tmp_path / 'out').mkdir()
    hide = f"""node_check.VISIBLE_SECONDS = 1
    seen = node_check._seen
    node_check._seen = lambda file: seen(file) and not (rank > 1 and {{hidden}})
    node_check.check_folders({str(tmp_path / 'out')!r}, [{str(tmp_path / 'cache')!r}])"""
    outputs = on_ranks(hide.format(hidden="'/out/' in file"))
    assert all('is not the same folder on node1' in out and 'output_dir' in out for out in outputs)
    outputs = on_ranks(hide.format(hidden="'/cache/' in file"))
    assert all('RESULT fine' in out for out in outputs)
    assert f'The cache folders {tmp_path / "cache"} (not on node1) are not on a volume' in outputs[0]
    outputs = on_ranks(hide.format(hidden='False'))
    assert all('RESULT fine' in out and 'WARNING: The cache' not in out for out in outputs)
    assert not list(tmp_path.rglob('.visible-*'))


BATCHES = """
    class Bucket(list):
        size_bucket, iteration_order = (512, {height}, 1), [[0, 1], [0, {row}]]
    class Data(list):
        iteration_order, buckets = [(0, 0), (0, {last})], [Bucket([1, 2])]
    node_check.check_batches({{'train': Data([1, 2]), 'rl': object()}})"""


def test_other_batches_are_an_error():
    assert all('RESULT fine' in out for out in on_ranks('pass' + BATCHES.format(row=2, last=1, height=512)))
    for change in ({'row': 'rank // 2'}, {'last': 'rank // 2'}, {'height': '512 + rank // 2'}):
        assert all('node1 has other batches of the dataset train than node0 (2 batches' in out
                   for out in on_ranks('pass' + BATCHES.format(**{'row': 2, 'last': 1, 'height': 512, **change})))


def test_flat_names_every_setting():
    names = node_check.flat({'a': {'b': 1, 'c': {}}, 'd': [{'e': 1}, {'e': 2}], 'f': [1, 2]})
    assert set(names) == {'a.b', 'a.c', 'd[0].e', 'd[1].e', 'f'}
    assert names['d[0].e'] == names['a.b'] != names['d[1].e']
    # The values go to the other machines, a key for a service among them.
    assert 'hunter2' not in str(node_check.flat({'api_key': 'hunter2'}))


class Noisy(torch.optim.SGD):
    """Draws from each of the generators, as Kron, Magma and stochastic rounding do."""

    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                p.data += torch.rand_like(p) + float(np.random.rand()) + random.random()


def test_copies_that_draw_random_numbers_stay_alike():
    weights = []
    for replica in range(2):
        torch.manual_seed(replica), np.random.seed(replica), random.seed(replica)
        parameter = torch.nn.Parameter(torch.zeros(4))
        steps = iter(range(100))
        optimizer = step_alike(Noisy([parameter], lr=1.0), lambda: next(steps))
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        seen = []
        for _ in range(3):
            before = parameter.detach().clone()
            optimizer.step()
            schedule.step()
            seen.append(parameter.detach() - before)
        assert not torch.allclose(seen[0], seen[1])
        weights.append(parameter.detach())
        # The replica's own numbers, for its noise and timesteps, go on as if nothing had been drawn.
        own = torch.rand(1), np.random.rand(), random.random()
        torch.manual_seed(replica), np.random.seed(replica), random.seed(replica)
        assert own == (torch.rand(1), np.random.rand(), random.random())
    assert torch.equal(*weights)


@pytest.mark.parametrize('name', ['Kron', 'Magma', 'Gravity'])
def test_the_optimizers_the_review_found(name):
    pytorch_optimizer = pytest.importorskip('pytorch_optimizer')
    weights = {}
    for alike in (True, False):
        for replica in range(2):
            torch.manual_seed(100 + replica)
            parameter = torch.nn.Parameter(torch.linspace(-1, 1, 64).reshape(8, 8))
            with same_random_numbers(0):
                optimizer = getattr(pytorch_optimizer, name)([parameter], lr=1e-2)
            if alike:
                step_alike(optimizer, lambda: 0)
            for step in range(5):
                parameter.grad = torch.sin(parameter.detach() * (step + 1))
                optimizer.step()
            weights.setdefault(alike, []).append(parameter.detach())
    assert torch.equal(*weights[True])
    assert not torch.equal(*weights[False])


def test_a_process_that_does_not_see_its_gpu_is_told_why(monkeypatch):
    chosen = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'set_device', chosen.append)
    monkeypatch.setenv('WORLD_SIZE', '8')
    monkeypatch.setenv('LOCAL_SIZE', '8')
    monkeypatch.setenv('LOCAL_RANK', '3')
    with pytest.raises(RuntimeError, match='Local rank 3 .* sees 1 GPU.*gpu-bind=none'):
        common.use_local_gpu()
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    common.use_local_gpu()
    assert chosen == [3]


def test_two_runs_of_one_second_get_their_own_directories(tmp_path):
    first, second = common.new_run_dir(tmp_path), common.new_run_dir(tmp_path)
    assert first != second and Path(first).is_dir() and Path(second).is_dir()
    (Path(first) / 'config.toml').touch()
    common._remove_if_empty(first)
    common._remove_if_empty(second)
    assert [str(p) for p in tmp_path.iterdir()] == [first]


def test_a_trainer_without_deepspeed_checks_its_config_and_folder_once(tmp_path):
    program = PROGRAM.replace("deepspeed.init_distributed('gloo', auto_mpi_discovery=False)",
                              "import torch; torch.distributed.init_process_group('gloo')")
    assert program != PROGRAM
    calls = """calls = []
    settings = node_check.check_settings
    node_check.check_settings = lambda *args: (calls.append(1), settings(*args))
    node_check.VISIBLE_SECONDS = 1
    node_check.check_run({{'lr': 1}}, {folder!r})
    node_check.check_run({{'lr': 2 * rank}}, {folder!r})
    assert calls == [1]"""
    for out in on_ranks(calls.format(folder=str(tmp_path / 'out')), program=program):
        assert 'RESULT fine' in out, out
    for out in on_ranks("node_check.check_run({'lr': rank // 2}, '.')", program=program):
        assert 'node1 has other settings: config lr' in out
    lost = f"""node_check.VISIBLE_SECONDS = 1
    if rank > 1:
        node_check._seen = lambda file: False
    node_check.check_run({{}}, {str(tmp_path / 'out')!r})"""
    for out in on_ranks(lost, program=program):
        assert 'is not the same folder on node1' in out, out
