"""How often an optimizer step waits for the GPU, and StableAdamW's scaling on the state of an 8-bit optimizer."""

import pytest
import torch
from torch.overrides import TorchFunctionMode

from optimizers.generic_optim import GenericOptim

bitsandbytes = pytest.importorskip('bitsandbytes', reason='bitsandbytes is not installed')
from optimizers import adamw_8bit
from utils.optimizer_factory import resolve_optimizer_class


class Reads(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.count += getattr(func, '__name__', '') in ('item', 'tolist', '__bool__', '__float__')
        return func(*args, **(kwargs or {}))


SHAPES = [(300, 300), (40, 7), (70, 100), (5,)]


def train(klass, steps=12, dtype=torch.float32, shapes=SHAPES, spoil=None, **options):
    """(how far the weights moved, the optimizer, its reads per step) after steps on gradients with a direction."""
    g = torch.Generator().manual_seed(0)
    start = [(torch.randn(s, generator=g) * 0.02).to(dtype) for s in shapes]
    params = [torch.nn.Parameter(t.clone()) for t in start]
    scales = [torch.randn(s[0], *[1] * (len(s) - 1), generator=g).exp() * 1e-3 for s in shapes]
    optimizer = klass(params, lr=1e-3, weight_decay=0.0, **options)
    for step in range(steps):
        for p, scale in zip(params, scales):
            p.grad = ((torch.randn(p.shape, generator=g) + 0.3) * scale).to(dtype)
        if spoil is not None and step == steps - 1:
            params[spoil].grad.view(-1)[3] = float('nan')
        with Reads() as reads:
            optimizer.step()
    return [p.detach().float() - s.float() for p, s in zip(params, start)], optimizer, reads.count


def off(a, b):
    return max(((x - y).norm() / y.norm()).item() for x, y in zip(a, b))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_stabilize_on_the_8bit_state(dtype):
    """The codes of the 8-bit second moment were taken for its values: a code of 0 made the step 0."""
    ours, optimizer, reads = train(adamw_8bit.AdamW8bitKahan, dtype=dtype, stabilize=True)
    assert {s['state2'].dtype for s in optimizer.state.values()} == {torch.uint8, torch.float32}
    want, reference, _ = train(adamw_8bit.AdamW8bitKahan, dtype=dtype, stabilize=True, min_8bit_size=10**9)
    assert {s['state2'].dtype for s in reference.state.values()} == {torch.float32}
    assert off(ours, want) < 0.15
    without = train(adamw_8bit.AdamW8bitKahan, dtype=dtype)[0]
    assert all(a.norm() > 2 * b.norm() > 0 for a, b in zip(without, ours)), 'the scaling does something'
    assert reads == 1


def test_the_8bit_second_moment_is_the_32bit_one():
    _, ours, _ = train(adamw_8bit.AdamW8bitKahan, shapes=[(300, 301)])
    _, want, _ = train(adamw_8bit.AdamW8bitKahan, shapes=[(300, 301)], min_8bit_size=10**9)
    (state,), (reference,) = ours.state.values(), want.state.values()
    got = ours._second_moment(state)
    assert ((got - reference['state2']).norm() / reference['state2'].norm()).item() < 0.03
    # 0.49 without block_wise: one scale for the tensor.
    whole = {'state2': state['state2'], 'qmap2': state['qmap2'], 'max2': torch.tensor([2.0])}
    assert torch.equal(ours._second_moment(whole), state['qmap2'][state['state2'].long()] * 2)


@pytest.fixture
def gpu(monkeypatch):
    """A GPU as far as the optimizer asks for one; .waits counts what bitsandbytes' step waits."""
    class Gpu:
        waits, current = 0, 'default'
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a: Gpu.current)
    monkeypatch.setattr(torch.cuda, 'default_stream', lambda *a: 'default')
    monkeypatch.setattr(adamw_8bit.bnb_optimizer, 'sync_gpu', lambda p: setattr(Gpu, 'waits', Gpu.waits + 1))
    return Gpu


@pytest.mark.parametrize('name', ['adamw8bit', 'AdamW8bitKahan'])
def test_the_step_does_not_wait_after_every_parameter(gpu, name):
    klass = resolve_optimizer_class({'type': name})[0]
    moved = train(klass, steps=2)[0]
    assert gpu.waits == 0
    train(bitsandbytes.optim.AdamW8bit, steps=2)
    assert gpu.waits == 2 * len(SHAPES), 'the wait of bitsandbytes is back after our step'
    gpu.waits, gpu.current = 0, 'another'
    again = train(klass, steps=2)[0]
    assert gpu.waits == 2 * len(SHAPES)
    assert all(torch.equal(a, b) for a, b in zip(moved, again)) and all(m.any() for m in moved)


@pytest.mark.filterwarnings('ignore:Paged optimizers')
def test_a_paged_optimizer_keeps_its_waits(gpu):
    train(adamw_8bit.AdamW8bit, steps=1, is_paged=True)
    assert gpu.waits == len(SHAPES) + 1


def test_a_failed_step_leaves_bitsandbytes_as_it_was(gpu, monkeypatch):
    wait = adamw_8bit.bnb_optimizer.sync_gpu
    monkeypatch.setattr(adamw_8bit.AdamW8bit, 'update_step', lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        train(adamw_8bit.AdamW8bit, steps=1)
    assert adamw_8bit.bnb_optimizer.sync_gpu is wait


def test_kahan_with_a_closure():
    p = torch.nn.Parameter(torch.ones(4))
    optimizer = adamw_8bit.AdamW8bitKahan([p], lr=0.1, stabilize=True)

    def closure():
        optimizer.zero_grad()
        loss = p.square().sum()
        loss.backward()
        return loss
    losses = [optimizer.step(closure).item() for _ in range(3)]
    assert losses[0] == 4.0 and losses[2] < losses[1]


@pytest.mark.parametrize('skip', [False, True])
def test_generic_optim_reads_once_for_all_its_parameters(skip):
    moved, optimizer, reads = train(GenericOptim, skip_invalid_grads=skip)
    few = train(GenericOptim, skip_invalid_grads=skip, shapes=SHAPES[:1])[2]
    assert reads == few == 2 + skip
    want = sum(p.grad.double().square().sum() for g in optimizer.param_groups for p in g['params']).sqrt().item()
    assert optimizer._grad_norm == pytest.approx(want, rel=1e-5)
    assert all(m.any() for m in moved)


def test_generic_optim_skips_the_parameters_with_a_bad_gradient(capsys):
    moved, optimizer, _ = train(GenericOptim, steps=1, spoil=1, skip_invalid_grads=True)
    assert [bool(m.any()) for m in moved] == [True, False, True, True] and all(m.isfinite().all() for m in moved)
    assert '1 parameter updates were skipped' in capsys.readouterr().out
    params = [p for g in optimizer.param_groups for p in g['params']]
    want = sum(p.grad.double().square().sum() for i, p in enumerate(params) if i != 1).sqrt().item()
    assert optimizer._grad_norm == pytest.approx(want, rel=1e-5)
    assert train(GenericOptim, steps=1, spoil=1)[0][1].isnan().any(), 'not skipped without the option'


def test_generic_optim_without_gradients():
    p = torch.nn.Parameter(torch.ones(2))
    optimizer = GenericOptim([p], lr=1e-3, skip_invalid_grads=True)
    optimizer.step()
    assert optimizer._grad_norm == 0.0 and torch.equal(p.detach(), torch.ones(2))
