"""The modules of a looped block: a Linear whose matrix other passes use too, with a LoRA of this pass, and the embedding that
tells the passes of a block without LoRAs apart."""

import torch
import torch.nn.functional as F
from torch import nn

from tools.comfyui_looped.looped import AddsPass, add_pass  # noqa: F401


class LoopLinear(nn.Module):
    """`base` (a Linear whose weight is the Parameter of every pass) plus up @ down of this pass.

    Not a Linear itself: what replaces Linears by type (fp8 training) or puts adapters on them (PEFT) then takes `base` and
    leaves the two factors, which are plain Parameters for the same reason.
    """
    # ComfyUI computes a Linear from its weight without calling it where its input may be overwritten (comfy.ops.linear_input_act).
    comfy_force_forward = True

    # Whether `weight` is the matrix the pass computes with, which a DoRA takes the norms of, or the one the passes share.
    whole = False

    def __init__(self, base, down, up):
        super().__init__()
        self.base = base
        self.loop_down = down   # (rank, in)
        self.loop_up = up       # (out, rank)

    # What code outside asks a Linear for.
    @property
    def weight(self):
        return self.whole_weight() if self.whole else self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def whole_weight(self):
        return self.base.weight.float() + self.loop_up.float() @ self.loop_down.float()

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
        used, value = add_pass(condition, self.loop_pass, 0)
        if used != self.loop_pass.numel():
            raise RuntimeError(f'[loop]: the condition of the block takes {used} numbers of a pass embedding of {self.loop_pass.numel()}')
        return value


def around_loops(network, names):
    """The names of the Linears with that of the LoopLinear in place of the one inside of it. A DoRA rescales the matrix it is on, so it goes
    around the whole of what a pass computes, as it does in a program that gets the pass as a block of its own. (A LoRA adds to
    either alike, and inside it is put on by type as on any Linear.)"""
    loops = {f'{name}.base': (name, m) for name, m in network.named_modules() if isinstance(m, LoopLinear)}
    for name in names:
        if name in loops:
            loops[name][1].whole = True
    return [loops[name][0] if name in loops else name for name in names]


def names_in_file(network):
    """A function from the names in `network` to those in its files: the Linear inside of a LoopLinear is an extra level of the
    module tree, not of the names. None for a network without any."""
    wrapped = {name for name, m in network.named_modules() if isinstance(m, LoopLinear)}
    if not wrapped:
        return None

    def rename(name):
        at = name.find('.base')
        while at >= 0:
            if name[:at] in wrapped and name[at + 5:at + 6] in ('', '.'):
                return name[:at] + name[at + 5:]
            at = name.find('.base', at + 1)
        return name
    return rename
