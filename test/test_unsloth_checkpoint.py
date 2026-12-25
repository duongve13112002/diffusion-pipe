"""activation_checkpointing = 'unsloth' (utils/unsloth_utils.py) against the same layers without a checkpoint and PyTorch's own checkpoint."""

import pytest
import torch
from torch.nn.functional import dropout
from torch.utils.checkpoint import checkpoint

from utils import unsloth_utils
from utils.unsloth_utils import unsloth_checkpoint

WAYS = {'plain': lambda f, *args: f(*args), 'pytorch': lambda f, *args: checkpoint(f, *args, use_reentrant=True),
        'unsloth': unsloth_checkpoint}


def gradients(way, layer, draw=lambda x: dropout(x, 0.5), count=3):
    """The gradients of `count` checkpointed calls in a row, and the next random numbers."""
    layer.zero_grad()
    torch.manual_seed(3)
    x = first = torch.arange(1., 33.).view(4, 8).requires_grad_()
    for _ in range(count):
        x, = WAYS[way](lambda h: (torch.tanh(layer(draw(h))),), x)
    x.square().sum().backward()
    return [layer.weight.grad.clone(), first.grad.clone(), torch.rand(2)]


@pytest.fixture
def layer():
    torch.manual_seed(0)
    layer = torch.nn.Linear(8, 8)
    torch.nn.init.normal_(layer.weight, std=0.05)
    return layer


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_dropout_is_drawn_again_as_in_the_forward(layer, monkeypatch):
    plain = gradients('plain', layer)
    assert same(gradients('pytorch', layer), plain)
    assert same(gradients('unsloth', layer), plain)
    # Without the state restored the gradients are those of other masks.
    monkeypatch.setattr(torch, 'set_rng_state', lambda state: None)
    wrong = gradients('unsloth', layer)
    assert (wrong[0] - plain[0]).norm() > 0.1 * plain[0].norm()


def test_the_generator_of_the_gpu_is_restored_too(layer, monkeypatch):
    """The state of "the GPU" is that of a generator of its own here."""
    gpu = torch.Generator()
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: gpu.get_state())
    restored = []
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state, device: restored.append(device) or gpu.set_state(state))

    def draw(x):
        return x * (torch.rand(x.shape, generator=gpu) > 0.5)
    results = []
    for way in ('plain', 'unsloth'):
        gpu.manual_seed(5)
        results.append(gradients(way, layer, draw) + [torch.rand(2, generator=gpu)])
    assert same(*results)
    assert restored and set(restored) == {torch.device('cpu')}
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state, device: None)
    gpu.manual_seed(5)
    assert not torch.equal(gradients('unsloth', layer, draw)[0], results[0][0])


def test_what_is_kept_in_ram_comes_back_to_its_own_device(layer, monkeypatch):
    plain = gradients('plain', layer)
    monkeypatch.setattr(unsloth_utils, 'OFFLOAD_THRESHOLD', 32)
    moves, to = [], torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, *args, **kwargs: moves.append(args[0]) or to(self, *args, **kwargs))
    assert same(gradients('unsloth', layer), plain)
    assert moves == ['cpu'] * 3 + [torch.device('cpu')] * 3


def test_a_layer_that_returns_one_tensor(layer):
    x = torch.randn(1, 8, requires_grad=True)
    for way in ('plain', 'unsloth'):
        layer.zero_grad()
        WAYS[way](layer, x).square().sum().backward()
        if way == 'plain':
            want = layer.weight.grad.clone()
    assert torch.equal(layer.weight.grad, want) and want.any()


def test_an_input_marked_no_backward_is_not_kept(layer):
    """MiniMax-H3's branch without a prompt: the recomputation gets None for it."""
    seen = []

    def forward(x, extra):
        seen.append(extra is None)
        return layer(x), extra
    x, extra = torch.randn(2, 8, requires_grad=True), torch.randn(2, 8)
    extra.no_backward = True
    unsloth_checkpoint(forward, x, extra)[0].sum().backward()
    assert seen == [False, True] and layer.weight.grad.any()
