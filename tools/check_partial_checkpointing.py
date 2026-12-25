"""Check activation checkpointing on a GPU: a part of the blocks without a checkpoint (activation_checkpointing_fraction), each kind of
checkpoint, dropout and block swapping, against the same network without any of them.

    python tools/check_partial_checkpointing.py
    python tools/check_partial_checkpointing.py --width 2048 --tokens 4096

Run it from the diffusion-pipe checkout, in the environment you train with. No weights are needed. Every line is two steps of a small
transformer with a LoRA, under the bfloat16 autocast: how far its LoRA gradients are from the reference, how often the blocks ran, the
time and the highest VRAM use. The exit code is 1 when gradients are off, a block ran more often than it should, or a line failed. The
tests check the same on the CPU; what needs the GPU is its random numbers, the swaps in their own stream and the numbers of the last two
columns. --cpu runs it without a GPU and without swapping; unsloth recomputes in float32 there (it restores the GPU's autocast), a small
difference.
"""

import argparse
import os
import sys
import time
from functools import partial

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from utils.offloading import ModelOffloader  # noqa: E402
from utils.unsloth_utils import unsloth_checkpoint  # noqa: E402

KINDS = {'none': None, 'true': partial(checkpoint, use_reentrant=False), 'reentrant': partial(checkpoint, use_reentrant=True),
         'unsloth': unsloth_checkpoint}
BLOCKS = 6


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv, self.up, self.down = nn.Linear(width, 3 * width), nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.requires_grad_(False)
        self.lora_a, self.lora_b = nn.Parameter(torch.randn(width, 8) / 8), nn.Parameter(torch.randn(8, width) / 8)
        self.runs = 0

    def forward(self, x):
        self.runs += 1
        q, k, v = (t.unflatten(-1, (-1, 64)).transpose(1, 2) for t in self.qkv(F.layer_norm(x, x.shape[-1:])).chunk(3, -1))
        x = x + F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + F.dropout(x, 0.2) @ self.lora_a @ self.lora_b
        return x + self.down(F.gelu(self.up(F.layer_norm(x, x.shape[-1:]))))


class Layer(nn.Module):
    def __init__(self, block, index, offloader):
        super().__init__()
        self.block, self.index, self.offloader = block, index, offloader

    def forward(self, x):
        self.offloader.wait_for_block(self.index)
        x = self.block(x)
        self.offloader.submit_move_blocks_forward(self.index)
        return x


def run(args, device, kind, plain, swap):
    """(the gradients of two steps, runs per block and step, seconds of the second step, GiB)"""
    torch.manual_seed(0)
    blocks = nn.ModuleList([Block(args.width) for _ in range(BLOCKS)])
    offloader = ModelOffloader('Block', blocks, BLOCKS, swap, True, device)
    if swap:
        offloader.prepare_block_devices_before_forward()
    else:
        blocks.to(device)
    layers = [Layer(block, i, offloader) for i, block in enumerate(blocks)]
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    gradients = []
    for step in range(2):
        torch.manual_seed(step)
        x = torch.randn(1, args.tokens, args.width, device=device, requires_grad=True)
        started = time.time()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            for i, layer in enumerate(layers):
                x = layer(x) if kind == 'none' or i >= BLOCKS - plain else KINDS[kind](layer, x)
        x.float().square().mean().backward()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        seconds = time.time() - started
        gradients += [p.grad.float().cpu() for p in blocks.parameters() if p.grad is not None]
        blocks.zero_grad()
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0.0
    return gradients, [block.runs / 2 for block in blocks], seconds, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--width', type=int, default=1024, help='a multiple of 64 (default: 1024)')
    parser.add_argument('--tokens', type=int, default=2048, help='default: 2048')
    parser.add_argument('--cpu', action='store_true', help='without a GPU and without block swapping')
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        parser.error('no GPU found; --cpu runs without one')
    device = torch.device('cpu' if args.cpu else 'cuda')
    print(f'torch {torch.__version__}, {"CPU" if args.cpu else torch.cuda.get_device_name()}')
    reference = run(args, device, 'none', 0, 0)[0]
    failed = False
    for swap in (0,) if args.cpu else (0, 1, 3):
        for kind in KINDS:
            for plain in (0,) if kind == 'none' else (0, 3, 6):
                name = f'activation_checkpointing {kind:9}, {plain if kind != "none" else BLOCKS} of {BLOCKS} blocks plain, {swap} swapped'
                try:
                    gradients, runs, seconds, peak = run(args, device, kind, plain, swap)
                except RuntimeError as e:
                    print(f'{name}: FAILED {type(e).__name__}: {str(e)[:300]}')
                    failed = True
                    continue
                off = max(float((a - b).norm() / b.norm()) for a, b in zip(gradients, reference, strict=True))
                good = off < 1e-2 and runs == [1 if kind == 'none' or i >= BLOCKS - plain else 2 for i in range(BLOCKS)]
                failed |= not good
                print(f'{name}: gradients {off:.0e} off, runs {[round(n, 1) for n in runs]}, {seconds * 1000:.0f} ms, {peak:.2f} GiB '
                      f'{"ok" if good else "WRONG"}')
    print('FAILED' if failed else 'All good.')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
