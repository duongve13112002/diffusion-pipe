"""A save that takes longer than a collective may wait: the other ranks wait for the one that writes, and the run goes on."""

import re
from pathlib import Path

import pytest

from test.test_rank_watch import FAST, finish, launch
from utils.saver import _CheckpointWrites

# Collectives give up after 2 s, and a save takes 5.
SHORT = """
from datetime import timedelta
rank_watch.collective_timeout = lambda: timedelta(seconds=2)
"""


@pytest.mark.parametrize('slow', [0, 1])
def test_the_ranks_wait_for_a_slow_writer(slow):
    results = finish(launch(f"""
from utils import common
common.SLOW_MEETING = 1.5
for step in range(2):
    if rank == {slow}:
        time.sleep(5)
    common.all_ok(None)
    print('saved', step, flush=True)
store = dist.distributed_c10d._get_default_store()
print('left behind', store.check(['meeting1']), flush=True)
""", settings=FAST + SHORT))
    assert [code for code, _ in results] == [0, 0, 0], results
    assert all('saved 1' in out for _, out in results)
    # One rank says who is missing, the lowest of those that wait.
    speaker = 0 if slow else 1
    assert re.search(rf'Waiting for global rank {slow} for \d+ minutes', results[speaker][1])
    assert not any('Waiting for' in out for r, (_, out) in enumerate(results) if r != speaker)
    assert 'left behind False' in results[2][1]


def test_without_the_watch_the_timeout_stays():
    """Nobody would notice that the missing rank has died."""
    results = finish(launch("""
from utils import common
rank_watch.stop()
rank_watch._watch = None
if rank == 0:
    time.sleep(6)
    os._exit(0)
common.all_ok(None)
print('saved', flush=True)
""", settings=FAST + SHORT))
    assert all(code != 0 and 'saved' not in out for code, out in results[1:])


def test_a_writer_that_fails_ends_those_that_wait():
    results = finish(launch("""
from utils import common
if rank == 0:
    time.sleep(3)
    raise OSError('the volume is gone')
common.all_ok(None)
""", settings=FAST + SHORT))
    assert all(code not in (0, None) for code, _ in results)
    assert all('OSError: the volume is gone' in out for _, out in results)


def test_an_error_of_the_writer_reaches_every_rank():
    results = finish(launch("""
from utils import common
if rank == 0:
    time.sleep(3)
try:
    common.all_ok(OSError('no space left') if rank == 0 else None)
except (OSError, RuntimeError) as e:
    print('heard', e, flush=True)
""", settings=FAST + SHORT))
    assert all('heard rank 0: OSError: no space left' in out for _, out in results)


def test_deepspeed_s_last_barrier_comes_after_the_wait(monkeypatch):
    """engine.save_checkpoint calls commit() between the last write and its barrier."""
    order = []
    monkeypatch.setattr('utils.saver.wait_if_watched', lambda: order.append('wait'))

    class Engine:
        def commit(self, info):
            order.append(info)
            return True
    assert _CheckpointWrites(Engine()).commit('info') is True
    assert order == ['wait', 'info']
    import inspect

    from deepspeed.runtime.engine import DeepSpeedEngine
    source = inspect.getsource(DeepSpeedEngine.save_checkpoint)
    commit, barrier = source.rindex('checkpoint_engine.commit('), source.rindex('dist.barrier()')
    assert source.rindex('_save_zero_checkpoint(') < commit < barrier


def test_a_whole_checkpoint_on_a_slow_volume(tmp_path):
    """Through DeepSpeed's own save_checkpoint, where the barrier is not ours."""
    results = finish(launch(f"""
import torch, deepspeed
from types import SimpleNamespace
from utils import saver, common
real = saver.torch_save_atomic
def slow(*args, **kwargs):
    if rank == 0:
        time.sleep(4)
    return real(*args, **kwargs)
saver.torch_save_atomic = slow
net = torch.nn.Linear(4, 4)
engine, *_ = deepspeed.initialize(model=net, model_parameters=net.parameters(), dist_init_required=False, config={{
    'train_micro_batch_size_per_gpu': 1, 'optimizer': {{'type': 'SGD', 'params': {{'lr': 0.1}}}}}})
engine.checkpoint_engine = saver._CheckpointWrites(engine.checkpoint_engine)
engine.save_checkpoint({str(tmp_path)!r}, tag='x', save_latest=False)
print('whole', flush=True)
""", settings=FAST + SHORT), seconds=120)
    assert all(code == 0 and 'whole' in out for code, out in results), results
    assert list(Path(tmp_path, 'x').glob('*.pt'))
