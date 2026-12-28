"""The modules of a looped block: a Linear whose matrix other passes use too, with a LoRA of this pass, and the embedding that
tells the passes of a block without LoRAs apart."""

import dataclasses
import inspect

import torch
import torch.nn.functional as F
from torch import nn


class LoopLinear(nn.Module):
    """`base` (a Linear whose weight is the Parameter of every pass) plus up @ down of this pass.

    Not a Linear itself: what replaces Linears by type (fp8 training) or puts adapters on them (PEFT) then takes `base` and
    leaves the two factors, which are plain Parameters for the same reason.
    """
    # ComfyUI computes a Linear from its weight without calling it where its input may be overwritten (comfy.ops.linear_input_act).
    comfy_force_forward = True

    def __init__(self, base, down, up):
        super().__init__()
        self.base = base
        self.loop_down = down   # (rank, in)
        self.loop_up = up       # (out, rank)

    # What code outside asks a Linear for.
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        out = self.base(x)
        dtype = torch.result_type(x, self.loop_down) if torch.is_autocast_enabled(x.device.type) else x.dtype
        x = F.linear(F.linear(x.to(dtype), self.loop_down.to(dtype)), self.loop_up.to(dtype))
        return out + x.to(out.dtype)

    def extra_repr(self):
        return f'rank={self.loop_down.shape[0]}'


class PassEmbedding(nn.Module):
    """What one pass of a block adds to the condition the block receives; zero at the start. A module of its own, so that
    ZeRO-3 gathers it when it is called."""

    def __init__(self, width, dtype=None, device=None):
        super().__init__()
        # One dimension: no weight decay, and not a matrix to Muon.
        self.loop_pass = nn.Parameter(torch.zeros(width, dtype=dtype, device=device))

    def forward(self, condition):
        used, value = _add(condition, self.loop_pass, 0)
        if used != self.loop_pass.numel():
            raise RuntimeError(f'[loop]: the condition of the block takes {used} numbers of a pass embedding of {self.loop_pass.numel()}')
        return value


def _add(value, embedding, at):
    """(where the next tensor's part begins, `value` with its part of the embedding added)."""
    if torch.is_tensor(value):
        rest = embedding.numel() - at
        if not rest:
            return at, value    # Qwen-Image 2.1 hands a tensor of zeros along with its modulation
        width = value.shape[-1]
        # A row for each of its shifts and scales (Wan's (batch, 1, 6, width)): as many as are left.
        shape = (value.shape[-2], width) if value.ndim > 3 and value.shape[-2] * width == rest else (width,)
        size = width * (shape[0] if len(shape) == 2 else 1)
        if size > rest:
            raise RuntimeError(f'[loop]: the condition of the block is wider than its pass embedding of {embedding.numel()}')
        return at + size, value + embedding[at:at + size].view(shape).to(value.dtype)
    if value is None or isinstance(value, (int, float)):
        return at, value
    if dataclasses.is_dataclass(value):
        fields = {}
        for field in dataclasses.fields(value):
            at, fields[field.name] = _add(getattr(value, field.name), embedding, at)
        return at, dataclasses.replace(value, **fields)
    done = []
    for item in value:
        at, item = _add(item, embedding, at)
        done.append(item)
    return at, tuple(done) if isinstance(value, tuple) else done


class AddsPass:
    """The forward pre-hook of a block that has a PassEmbedding: finds the condition among the arguments by its name."""

    def __init__(self, names):
        self.names = names

    def __call__(self, block, args, kwargs):
        for name in self.names:
            if name in kwargs:
                return args, {**kwargs, name: block.loop_embedding(kwargs[name])}
        parameters = list(inspect.signature(type(block).forward).parameters)[1:]
        for name in self.names:
            if name in parameters and parameters.index(name) < len(args):
                i = parameters.index(name)
                return (*args[:i], block.loop_embedding(args[i]), *args[i + 1:]), kwargs
        raise RuntimeError(f'[loop]: {type(block).__name__} was called without {" / ".join(self.names)}, which its pass embedding goes on')
