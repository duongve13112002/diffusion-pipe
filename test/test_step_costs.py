"""The per-step work around the training step that is done for all tensors at once: the gradient norm and clipping, the size of
the step, the gradient reduction with one data-parallel rank, the scalars of the log. Each must give what the calls per tensor
gave."""

import json
import math
import pathlib
import subprocess
import sys
import types

import pytest
import torch
import torch.multiprocessing as mp
from torch.utils._python_dispatch import TorchDispatchMode

from utils import patches, step_stats


def parameters(count=12, dtypes=(torch.float32, torch.bfloat16, torch.float16), scale=1.0):
    g = torch.Generator().manual_seed(3)
    made = []
    for i in range(count):
        dtype = dtypes[i % len(dtypes)]
        p = torch.nn.Parameter((torch.randn(5 + i, 7, generator=g)).to(dtype))
        p.grad = (scale * torch.randn(5 + i, 7, generator=g)).to(dtype)
        made.append(p)
    return made


class Calls(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.__name__)
        return func(*args, **(kwargs or {}))


@pytest.fixture
def one_rank(monkeypatch):
    monkeypatch.setattr(patches.groups, '_get_data_parallel_group', lambda: None)
    for module in (patches, step_stats):
        monkeypatch.setattr(module, 'dist', types.SimpleNamespace(
            get_world_size=lambda group=None: 1, all_reduce=lambda *args, **kwargs: None, ReduceOp=torch.distributed.ReduceOp))


@pytest.mark.parametrize('max_norm', [0.1, 1e6])
def test_clipping_gives_the_gradients_the_loop_gave(one_rank, max_norm):
    params = parameters()
    loop = [p.grad.clone() for p in params]
    norm = torch.stack([g.float().norm(2.0) for g in loop]).square().sum().sqrt()
    found = patches.clip_grad_norm_(params, max_norm)
    assert found.item() == pytest.approx(norm.item(), rel=1e-6)
    factor = torch.min(torch.tensor([1.0]), torch.tensor([max_norm]) / (found + 1e-6))
    for p, g in zip(params, loop):
        assert torch.equal(p.grad, g.mul_(factor)), p.dtype


def test_a_gradient_with_nan_or_inf_gives_such_a_norm(one_rank):
    for value in (math.nan, math.inf):
        for i in range(3):
            params = parameters(3)
            params[i].grad[0, 0] = value
            assert not torch.isfinite(patches.grad_norm(params))


def test_the_norm_and_the_clipping_take_as_many_calls_for_many_tensors_as_for_few(one_rank):
    counts = []
    for count in (4, 40):
        with Calls() as calls:
            patches.clip_grad_norm_(parameters(count, dtypes=[torch.float32]), 0.1)
        # Without the ones that made the parameters.
        with Calls() as making:
            parameters(count, dtypes=[torch.float32])
        counts.append(len(calls.names) - len(making.names) - calls.names.count('detach.default'))
    assert abs(counts[1] - counts[0]) <= making.names.count('detach.default')
    assert '_foreach_norm.Scalar' in calls.names and '_foreach_mul_.Tensor' in calls.names


def stats_of(params, step):
    engine = types.SimpleNamespace(gradient_clipping=lambda: 0.0, mpu=None, module=torch.nn.ParameterList(params),
                                   grid=types.SimpleNamespace(get_model_parallel_group=lambda: None))
    stats = step_stats.StepStats(engine, True)
    stats.before_step(True)
    before = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p in params:
            step(p)
    changed = sum(((p.detach().float() - b.float()).double() ** 2).sum().item() for p, b in zip(params, before))
    weight = sum((b.double() ** 2).sum().item() for b in before)
    after = [p.detach().clone() for p in params]
    found = stats.after_step()
    assert all(torch.equal(p, a) for p, a in zip(params, after)), 'measuring changed a weight'
    return found, math.sqrt(changed), math.sqrt(weight)


@pytest.mark.parametrize('group_bytes', [1, 1500, 1 << 28])
def test_the_size_of_the_step_is_that_of_all_tensors(one_rank, monkeypatch, group_bytes):
    monkeypatch.setattr(step_stats, 'GROUP_BYTES', group_bytes)
    params = parameters()
    found, changed, weight = stats_of(params, lambda p: p.add_(p.grad, alpha=0.05))
    assert found['train/update_norm'] == pytest.approx(changed, rel=1e-6) and changed > 0.1
    assert found['train/update_ratio'] == pytest.approx(changed / weight, rel=1e-6)


def test_the_groups_are_small_and_on_one_device(monkeypatch):
    monkeypatch.setattr(step_stats, 'GROUP_BYTES', 4 * 100)
    tensors = [torch.empty(n, device=device) for n, device in
               [(60, 'cpu'), (30, 'meta'), (30, 'cpu'), (30, 'cpu'), (500, 'cpu'), (80, 'meta'), (10, 'cpu'), (90, 'cpu')]]
    assert step_stats.StepStats._groups([torch.empty(0), torch.ones(2)]) == [[0, 1]]
    groups = step_stats.StepStats._groups(tensors)
    assert sorted(i for group in groups for i in group) == list(range(8))
    assert sorted(groups) == [[0, 2], [1], [3], [4], [5], [6, 7]]


class Mixed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.first = torch.nn.Parameter(torch.randn(6, 5, generator=g))
        self.second = torch.nn.Parameter(torch.randn(5, 4, generator=g).to(torch.bfloat16))
        self.unused = torch.nn.Parameter(torch.randn(3, generator=g))

    def forward(self, x):
        return (x @ self.first).to(torch.bfloat16) @ self.second


def _reduce(rank, world, init_file, folder):
    import os
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank, world_size=world,
                               verbose=False)
    from deepspeed.runtime.engine import DeepSpeedEngine
    from utils.pipeline import ManualPipelineModule
    names = ('_reduce_non_expert_gradients', 'allreduce_and_copy')
    theirs = {name: getattr(DeepSpeedEngine, name) for name in names}
    patches.apply_patches()
    ours = {name: getattr(DeepSpeedEngine, name) for name in names}
    assert all(ours[name] is not theirs[name] for name in names)
    results = {}
    for sent_as in (torch.float32, torch.bfloat16):
        for which, functions in (('theirs', theirs), ('ours', ours)):
            for name, function in functions.items():
                setattr(DeepSpeedEngine, name, function)
            pipe = ManualPipelineModule(layers=[Mixed()], num_stages=1, loss_fn=lambda out, t: (out.float() - t).square().mean(),
                                        dynamic_shape=True)
            params = list(pipe.parameters())
            engine, *_ = deepspeed.initialize(
                model=pipe, model_parameters=params, optimizer=torch.optim.SGD(params, lr=0.0),
                config={'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1, 'steps_per_print': 10**9})
            engine.communication_data_type = sent_as
            kept, reduced = [], []
            step = engine.optimizer.step
            engine.optimizer.step = lambda *args, **kwargs: (kept.extend(p.grad.clone() for p in params), step(*args, **kwargs))[1]
            all_reduce = deepspeed.comm.all_reduce
            deepspeed.comm.all_reduce = lambda tensor, *args, **kwargs: (reduced.append(tensor.numel()),
                                                                         all_reduce(tensor, *args, **kwargs))[1]
            g = torch.Generator().manual_seed(rank)
            engine.train_batch(iter([(torch.randn(2, 6, generator=g), torch.randn(2, 4, generator=g))]))
            deepspeed.comm.all_reduce = all_reduce
            results[f'{sent_as} {which}'] = [[str(k.dtype), k.double().tolist()] for k in kept], sum(n > 1 for n in reduced)
    with open(f'{folder}/{rank}.json', 'w') as f:
        json.dump(results, f)


@pytest.mark.parametrize('world', [1, 2])
def test_the_gradients_the_optimizer_gets_are_the_ones_deepspeed_gave_it(tmp_path, world):
    mp.spawn(_reduce, args=(world, str(tmp_path / 'init'), str(tmp_path)), nprocs=world)
    results = json.loads((tmp_path / '0.json').read_text())
    by_dtype = {}
    for sent_as in ('torch.float32', 'torch.bfloat16'):
        (theirs, their_calls), (ours, our_calls) = results[f'{sent_as} theirs'], results[f'{sent_as} ours']
        assert ours == theirs and len(ours) == 3
        # The weight nothing uses gets zeros, which momentum and weight decay act on.
        assert ours[2] == ['torch.float32', [0.0] * 3] and any(any(row) for row in ours[0][1])
        assert their_calls == 2 and our_calls == (0 if world == 1 else 2)
        by_dtype[sent_as] = ours[0]
    # Sent in bf16 the float32 gradient is rounded, with one rank as well.
    assert by_dtype['torch.float32'] != by_dtype['torch.bfloat16']


def test_the_scalars_of_a_step_are_one_event(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir=str(tmp_path / 'one'))
    each = SummaryWriter(log_dir=str(tmp_path / 'each'))
    scalars = {'train/loss': torch.tensor(0.25), 'train/lr': 1e-4, 'train/grad_norm': float('nan'), 'n': 3}
    for step in (5, 10):
        step_stats.write_scalars(writer, scalars, step)
        for name, value in scalars.items():
            each.add_scalar(name, value, step)
    writer.close()
    each.close()
    found = []
    for name in ('one', 'each'):
        events = EventAccumulator(str(tmp_path / name)).Reload()
        found.append({tag: [(e.step, repr(e.value)) for e in events.Scalars(tag)] for tag in events.Tags()['scalars']})
    assert found[0] == found[1] and set(found[0]) == set(scalars)


def test_the_script_for_the_gpu_runs():
    script = pathlib.Path(__file__).parent.parent / 'tools' / 'check_step_costs.py'
    ran = subprocess.run([sys.executable, str(script), '--cpu'], capture_output=True, text=True)
    assert ran.returncode == 0 and ran.stdout.count('ok: ') == 6 and 'FAILED' not in ran.stdout, ran.stdout + ran.stderr
