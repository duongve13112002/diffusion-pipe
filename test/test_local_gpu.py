"""Every process of a node uses its own GPU only: nothing asks the first one for memory, neither while the modules are
imported nor in the threads beside the training loop."""

import os
import subprocess
import sys
import threading

import pytest
import torch

from utils import ema, offloading
from utils.common import select_local_gpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Imports a module as a process with two GPUs does, up to the import that asks the current GPU for its memory.
IMPORT = '''
import importlib.abc, os, sys
sys.path[:0] = [{root!r}, {root!r} + '/test', {root!r} + '/tools']
import conftest
import torch
chosen = []
torch.cuda.device_count = lambda: 2
torch.cuda.set_device = chosen.append

class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == 'comfy.model_management':
            print('CHOSEN', chosen, flush=True)
            os._exit(0)

sys.meta_path.insert(0, Watch())
sys.argv = [{module!r}, '--config', 'none.toml']
__import__({module!r}, fromlist=['x'])
print('NEVER IMPORTED', flush=True)
os._exit(0)
'''


@pytest.mark.parametrize('module', ['train', 'utils.dataset', 'models.base', 'utils.patches', 'distill_refiner'])
def test_the_gpu_is_chosen_before_comfyui_asks_for_its_memory(module):
    environ = {**os.environ, 'LOCAL_RANK': '1', 'WORLD_SIZE': '2'}
    run = subprocess.run([sys.executable, '-c', IMPORT.format(root=ROOT, module=module)], env=environ, cwd=ROOT,
                         capture_output=True, text=True, timeout=300)
    assert 'CHOSEN [1]' in run.stdout, run.stdout + run.stderr[-3000:]


@pytest.mark.parametrize('environ, gpus, chosen', [
    ({'LOCAL_RANK': '3'}, 8, [3]),
    ({'OMPI_COMM_WORLD_LOCAL_RANK': '2'}, 8, [2]),
    ({'LOCAL_RANK': '1', 'OMPI_COMM_WORLD_LOCAL_RANK': '2'}, 8, [1]),
    ({'LOCAL_RANK': '0'}, 8, []),
    ({}, 8, []),
    ({'LOCAL_RANK': '-1'}, 8, []),
    ({'LOCAL_RANK': '1'}, 1, []),   # a launcher that shows each process one GPU
    ({'LOCAL_RANK': '1'}, 0, []),   # no GPU
])
def test_only_a_gpu_that_is_there_is_chosen(monkeypatch, environ, gpus, chosen):
    calls = []
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: gpus)
    monkeypatch.setattr(torch.cuda, 'set_device', calls.append)
    select_local_gpu(environ)
    assert calls == chosen


@pytest.fixture
def gpu_of_thread(monkeypatch):
    """The current GPU as CUDA keeps it: one for each thread, the first one in a new thread. This thread's is 5."""
    current = threading.local()
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: getattr(current, 'gpu', 0))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda gpu: setattr(current, 'gpu', gpu))
    torch.cuda.set_device(5)
    return torch.cuda.current_device


def test_block_swap_moves_the_blocks_on_the_gpu_of_the_process(monkeypatch, gpu_of_thread):
    seen = []
    monkeypatch.setattr(offloading, 'swap_weight_devices_cuda',
                        lambda *args: seen.append((gpu_of_thread(), threading.current_thread() is threading.main_thread())))
    blocks = [torch.nn.Linear(2, 2) for _ in range(3)]
    offloader = offloading.Offloader('test', blocks, 3, 1, torch.device('cuda'))
    offloader._submit_move_blocks(0, 2)
    offloader._wait_blocks_move(2)
    assert seen == [(5, False)]


def test_the_ema_thread_waits_on_the_gpu_of_the_process(monkeypatch, gpu_of_thread):
    seen = []

    class Event:
        def record(self):
            pass

        def synchronize(self):
            seen.append((gpu_of_thread(), threading.current_thread() is threading.main_thread()))

    class OnGPU(torch.nn.Parameter):
        is_cuda = True

    weight = torch.nn.Parameter(torch.ones(2))
    weight.original_name = 'weight'
    average = ema.ParameterEMA([('weight', weight)], 0.5, device='cpu')
    average._staging = {'weight': torch.zeros(2)}
    average.params = {'weight': OnGPU(torch.full((2,), 3.0))}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    average._update_in_background(0.5)
    average.wait()
    assert seen == [(5, False)]
    assert average.shadow['weight'].tolist() == [2.0, 2.0]
