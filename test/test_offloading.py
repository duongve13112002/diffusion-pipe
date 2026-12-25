"""Block swap (utils/offloading.py) when a pipeline layer calls its block more than once, on CPU.

MOSS-Image runs a block once per group of samples of one text length, so a block's backward hook fires several times in
one backward pass. The swap it starts has to happen once: a second one takes the block that is already on the CPU for
the one on the GPU, and the two blocks end up sharing one set of weights.
"""

import contextlib
import threading
import types

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from models import moss_image as mi
from utils.offloading import ModelOffloader
from utils.unsloth_utils import unsloth_checkpoint

from test.test_moss_image import loaded_pipeline, single_process, text_batch, tiny_reference  # noqa: F401


class TrackedOffloader(ModelOffloader):
    """The offloader with the weights left where they are: it keeps where each block would be and refuses a move that
    does not fit (a block to the CPU that is not on the GPU, or the other way round)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moves = []

    def prepare_block_devices_before_forward(self):
        first_on_cpu = self.num_blocks - self.blocks_to_swap
        self.on_gpu = [i < first_on_cpu for i in range(self.num_blocks)]

    def _submit_move_blocks(self, to_cpu, to_cuda):
        assert self.on_gpu[to_cpu], f'block {to_cpu} is moved to the CPU, where it is already'
        assert not self.on_gpu[to_cuda], f'block {to_cuda} is moved to the GPU, where it is already'
        self.on_gpu[to_cpu], self.on_gpu[to_cuda] = False, True
        self.moves.append((to_cpu, to_cuda))


def swapping_pipeline(num_layers, blocks_to_swap):
    pipe = loaded_pipeline(tiny_reference(num_layers=num_layers))
    pipe.offloader = TrackedOffloader('Block', pipe.diffusion_model.layers, num_layers, blocks_to_swap, True,
                                      torch.device('cpu'))
    pipe.offloader.prepare_block_devices_before_forward()
    return pipe, pipe.to_layers()


def step(pipe, layers, lengths, mode, plain=0):
    """One forward and backward, each block with a check that it is on the GPU when it runs. The last `plain` blocks run without a
    checkpoint. The moves of the backward."""
    offloader = pipe.offloader
    _, (text, mask) = text_batch(lengths)
    values = (torch.randn(len(lengths), 128, 4, 6), torch.linspace(0.1, 0.9, len(lengths)), text, mask)
    handles = [block.register_forward_pre_hook(lambda *_, i=i: check_on_gpu(offloader, i))
               for i, block in enumerate(pipe.diffusion_model.layers)]
    first_plain = len(pipe.diffusion_model.layers) - plain
    for layer in layers:
        if mode == 'none' or not isinstance(layer, mi.TransformerLayer) or layer.block_idx >= first_plain:
            values = layer(values)
        elif mode == 'unsloth':
            values = unsloth_checkpoint(lambda *v, layer=layer: layer(v), *values)
        else:
            values = checkpoint(lambda *v, layer=layer: layer(v), *values, use_reentrant=mode == 'reentrant')
    forward_moves = len(offloader.moves)
    values.square().mean().backward()
    for handle in handles:
        handle.remove()
    return offloader.moves[forward_moves:]


def check_on_gpu(offloader, i):
    assert offloader.on_gpu[i], f'block {i} runs while its weights are on the CPU'


@pytest.mark.parametrize('mode', ['none', 'not reentrant', 'reentrant', 'unsloth'])
@pytest.mark.parametrize('lengths', [[6], [6, 6], [5, 9], [5, 9, 7]])
@pytest.mark.parametrize('num_layers,blocks_to_swap', [(3, 1), (5, 2), (6, 4)])
def test_one_swap_per_layer_and_backward_pass(num_layers, blocks_to_swap, lengths, mode):
    pipe, layers = swapping_pipeline(num_layers, blocks_to_swap)
    start = list(pipe.offloader.on_gpu)
    for _ in range(2):
        moves = step(pipe, layers, lengths, mode)
        assert len(moves) == len(set(moves)) == blocks_to_swap
        # The next step finds every block where the first one did.
        assert pipe.offloader.on_gpu == start


@pytest.mark.parametrize('mode', ['not reentrant', 'reentrant', 'unsloth'])
@pytest.mark.parametrize('blocks_to_swap', [1, 3, 4])
@pytest.mark.parametrize('plain', [1, 2, 4, 6])
def test_blocks_without_a_checkpoint_beside_checkpointed_ones_are_swapped(plain, blocks_to_swap, mode):
    """With an evaluation between two steps, which leaves the blocks elsewhere."""
    pipe, layers = swapping_pipeline(6, blocks_to_swap)
    offloader = pipe.offloader
    start = list(offloader.on_gpu)
    for _ in range(2):
        moves = step(pipe, layers, [5, 9], mode, plain)
        assert len(moves) == len(set(moves)) == blocks_to_swap
        assert offloader.on_gpu == start
        offloader.set_forward_only(True)
        _, (text, mask) = text_batch([5])
        values = (torch.randn(1, 128, 4, 6), torch.tensor([0.5]), text, mask)
        with torch.no_grad():
            for layer in layers:
                if isinstance(layer, mi.TransformerLayer):
                    assert offloader.on_gpu[layer.block_idx]
                values = layer(values)
        offloader.set_forward_only(False)
        offloader.prepare_block_devices_before_forward()


@pytest.mark.parametrize('mode', ['none', 'not reentrant'])
@pytest.mark.parametrize('blocks_to_swap', [1, 3, 4])
def test_blocks_that_train_nothing_are_swapped_back_too(blocks_to_swap, mode):
    """[adapter] exclude_modules can leave the first blocks out: they have a backward only when their inputs need a gradient."""
    pipe, layers = swapping_pipeline(6, blocks_to_swap)
    for p in pipe.diffusion_model.parameters():
        p.requires_grad_(False)
    for block in pipe.diffusion_model.layers[3:]:
        block.requires_grad_(True)
    start = list(pipe.offloader.on_gpu)
    for _ in range(2):
        assert len(step(pipe, layers, [5, 9], mode, plain=2)) == blocks_to_swap
        assert pipe.offloader.on_gpu == start


def test_the_weight_of_an_adapted_layer_is_copied_once(monkeypatch):
    """peft's layer and its base_layer both give it."""
    import peft

    from utils.offloading import swap_weight_devices_cuda
    stream = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'Stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda *_: None)
    copies, to = [], torch.Tensor.to
    # On the CPU .to('cpu') copies nothing.
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, *args, **kwargs: copies.append(1) or to(self, *args, **kwargs).clone())
    blocks = [peft.get_peft_model(torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)),
                                  peft.LoraConfig(r=2, target_modules=['0'])) for _ in range(2)]
    layers = [(block.base_model.model[0].base_layer, block.base_model.model[1]) for block in blocks]
    before = [[layer.weight.detach().clone() for layer in pair] for pair in layers]
    copies.clear()
    swap_weight_devices_cuda(torch.device('cpu'), *blocks)
    assert len(copies) == 2
    for pair, held in zip(layers, before):
        for layer, weight in zip(pair, held):
            assert torch.equal(layer.weight, weight)


class SlowOffloader(ModelOffloader):
    """Swaps in the thread as on a GPU, but each one waits before it starts. It keeps what ran in which order."""

    def __init__(self, *args):
        super().__init__(*args)
        self.log, self.may_start = [], threading.Event()

    def swap_weight_devices(self, to_cpu, to_gpu):
        self.may_start.wait(0.5)
        self.log.append('swap')


@pytest.fixture
def after_forward_only(monkeypatch):
    """The offloader as evaluation, a preview or a rollout leaves it: the swaps of the last blocks are still to run."""
    from utils import offloading
    offloader = SlowOffloader('Block', [torch.nn.Linear(2, 2) for _ in range(4)], 4, 2, True, torch.device('cpu'))
    monkeypatch.setattr(offloading, 'weights_to_device', lambda *_: offloader.log.append('place'))
    offloader.set_forward_only(True)
    for i in range(4):
        offloader.wait_for_block(i)
        offloader.submit_move_blocks_forward(i)
    assert offloader.futures
    return offloader


@pytest.mark.parametrize('swapping', [True, False])
def test_blocks_are_placed_after_the_swaps_under_way(after_forward_only, monkeypatch, swapping):
    offloader = after_forward_only
    if not swapping:
        offloader.disable_block_swap()
        monkeypatch.setattr(torch.nn.Linear, 'to', lambda *_: offloader.log.append('place'))
    offloader.prepare_block_devices_before_forward()
    assert offloader.log == ['swap'] * 4 + ['place'] * 4
    assert not offloader.futures


def test_a_swap_that_failed_is_not_passed_over(after_forward_only, monkeypatch):
    def fail(*_):
        raise RuntimeError('out of memory')
    offloader = after_forward_only
    offloader.finish_moves()
    monkeypatch.setattr(offloader, 'swap_weight_devices', fail)
    offloader.submit_move_blocks_forward(0)
    with pytest.raises(RuntimeError, match='out of memory'):
        offloader.prepare_block_devices_before_forward()
