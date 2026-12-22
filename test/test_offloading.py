"""Block swap (utils/offloading.py) when a pipeline layer calls its block more than once, on CPU.

MOSS-Image runs a block once per group of samples of one text length, so a block's backward hook fires several times in
one backward pass. The swap it starts has to happen once: a second one takes the block that is already on the CPU for
the one on the GPU, and the two blocks end up sharing one set of weights.
"""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from models import moss_image as mi
from utils.offloading import ModelOffloader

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


def swapping_pipeline(num_layers, blocks_to_swap, reentrant=False):
    pipe = loaded_pipeline(tiny_reference(num_layers=num_layers))
    pipe.offloader = TrackedOffloader('Block', pipe.diffusion_model.layers, num_layers, blocks_to_swap, True,
                                      torch.device('cpu'), reentrant)
    pipe.offloader.prepare_block_devices_before_forward()
    return pipe, pipe.to_layers()


def step(pipe, layers, lengths, mode):
    """One forward and backward, each block with a check that it is on the GPU when it runs. The moves of the backward."""
    offloader = pipe.offloader
    _, (text, mask) = text_batch(lengths)
    values = (torch.randn(len(lengths), 128, 4, 6), torch.linspace(0.1, 0.9, len(lengths)), text, mask)
    handles = [block.register_forward_pre_hook(lambda *_, i=i: check_on_gpu(offloader, i))
               for i, block in enumerate(pipe.diffusion_model.layers)]
    for layer in layers:
        if mode == 'none' or not isinstance(layer, mi.TransformerLayer):
            values = layer(values)
        else:
            values = checkpoint(lambda *v, layer=layer: layer(v), *values, use_reentrant=mode == 'reentrant')
    forward_moves = len(offloader.moves)
    values.square().mean().backward()
    for handle in handles:
        handle.remove()
    return offloader.moves[forward_moves:]


def check_on_gpu(offloader, i):
    assert offloader.on_gpu[i], f'block {i} runs while its weights are on the CPU'


@pytest.mark.parametrize('mode', ['none', 'not reentrant', 'reentrant'])
@pytest.mark.parametrize('lengths', [[6], [6, 6], [5, 9], [5, 9, 7]])
@pytest.mark.parametrize('num_layers,blocks_to_swap', [(3, 1), (5, 2), (6, 4)])
def test_one_swap_per_layer_and_backward_pass(num_layers, blocks_to_swap, lengths, mode):
    pipe, layers = swapping_pipeline(num_layers, blocks_to_swap, reentrant=mode == 'reentrant')
    start = list(pipe.offloader.on_gpu)
    for _ in range(2):
        moves = step(pipe, layers, lengths, mode)
        assert len(moves) == len(set(moves)) == blocks_to_swap
        # The next step finds every block where the first one did.
        assert pipe.offloader.on_gpu == start
