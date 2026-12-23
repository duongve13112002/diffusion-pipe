"""The GMFlow policy of pi-Flow (arXiv 2510.14974): one forward of a few-step model gives, for every pixel of the latents, a
mixture of Gaussians over the clean value instead of one velocity. From it follows the velocity at any later state of the same
step in closed form, so the way through the step can bend while the network ran once.

Needs torch only: the training (utils/turbo) and the ComfyUI nodes in this folder share it.

States are written as z = (1 - s) x0 + s n, s the share of noise."""

import math

import torch
from torch import nn
import torch.nn.functional as F

LEAST = 1e-6
LOGSTD_WIDTH = 1024
# Euler steps the training looks ahead of a state, of policy_substeps for the whole sample.
WINDOW = 3


class Mixture:
    """x0 [B, K, C, ...]: the components' means at the state z [B, C, ...] with a share of noise s. logweights: the same shape,
    alike in all channels C. logstd [B, 1, 1, ...]: of the velocity."""

    def __init__(self, z, s, x0, logweights, logstd):
        self.z, self.s = z.float(), max(float(s), LEAST)
        self.x0 = x0.float()
        self.logweights = logweights.float().log_softmax(1)
        self.variance = (2 * logstd.float()).exp() * self.s ** 2

    def copy(self, logweights=None, variance=None):
        new = object.__new__(Mixture)
        new.z, new.s, new.x0 = self.z, self.s, self.x0
        new.logweights = self.logweights if logweights is None else logweights
        new.variance = self.variance if variance is None else variance
        return new

    def detach(self):
        new = self.copy(self.logweights.detach(), self.variance.detach())
        new.z, new.x0 = self.z.detach(), self.x0.detach()
        return new

    def dropped(self, keep):
        """keep [B, K], bool: without the other components. A sample that would keep none keeps all."""
        keep = keep | ~keep.any(1, keepdim=True)
        keep = keep.view(*keep.shape, *[1] * (self.x0.ndim - 2)).to(self.logweights.device)
        return self.copy(self.logweights.masked_fill(~keep, -math.inf).log_softmax(1))

    def cooled(self, temperature):
        if temperature >= 1:
            return self
        temperature = max(temperature, LEAST)
        return self.copy((self.logweights / temperature).log_softmax(1), self.variance * temperature)

    def clean(self, z, s):
        """The mean of x0 for a later state z of the same step."""
        s = max(float(s), LEAST)
        a, a0 = (1 - s) / s, (1 - self.s) / self.s
        zeta = a * a - a0 * a0
        nu = (a / s * z - a0 / self.s * self.z).unsqueeze(1)
        spread = (self.variance * zeta + 1).clamp(min=LEAST)
        means = (self.variance * nu + self.x0) / spread
        gain = (self.x0 * (nu - 0.5 * zeta * self.x0)).sum(2, keepdim=True) / spread
        return ((self.logweights + gain).softmax(1) * means).sum(1)

    def velocity(self, z, s):
        return (z - self.clean(z, s)) / max(float(s), LEAST)

    def follow(self, z, shares):
        """The state at the last of these shares of noise, from z at the first, by Euler steps between them."""
        for here, there in zip(shares, shares[1:]):
            z = z + (there - here) * self.velocity(z, here)
        return z


def mixture_of(raw, components, unpack, clean, z, s, fold):
    """The policy at the states z with a share of noise s, from what MixtureHead.around() gave. unpack(y): y in the layout of
    the latents. clean(y): the clean latents a prediction y stands for. fold: unfolded()'s size."""
    values = [unpack(raw[:, i]) for i in range(2 * components + 1)]
    x0 = torch.stack([unfolded(clean(y), fold) for y in values[:components]], 1)
    logweights = torch.stack([unfolded(w, fold) for w in values[components:-1]], 1)
    logstd = values[-1].flatten(1)[:, 0].view(-1, 1, 1, *[1] * (z.ndim - 2))
    return Mixture(unfolded(z, fold), s, x0, logweights, logstd)


def substeps(start, end, share, total):
    """The shares of noise between two positions 0..1 of the sampler's schedule, `total` steps for all of it. share(position):
    the schedule."""
    count = max(math.ceil((start - end) * total - 1e-6), 1)
    return [share(start + (end - start) * i / count) for i in range(count + 1)]


def grid(steps, final_step_scale):
    """The positions of the steps, from 1 down and without the final 0: evenly spaced but for the last, which is shorter."""
    size = 1 / (steps - 1 + final_step_scale)
    return [1 - i * size for i in range(steps)]


def temperature_for(steps):
    return min(max(0.1 * (steps - 1), 0.0), 1.0)


def unfolded(x, size, back=False):
    """Latents [B, C, ..., H, W] whose channels hold size x size smaller pixels each (Flux.2's VAE), with those side by side."""
    if size == 1:
        return x
    b, c, *middle, h, w = x.shape
    if back:
        x = x.reshape(b, c, *middle, h // size, size, w // size, size)
        x = x.movedim((-3, -1), (2, 3))
        return x.reshape(b, c * size ** 2, *middle, h // size, w // size)
    x = x.reshape(b, c // size ** 2, size, size, *middle, h, w)
    x = x.movedim((2, 3), (-3, -1))
    return x.reshape(b, c // size ** 2, *middle, h * size, w * size)


def pixel_groups(channels, width):
    """Which pixel of its patch each of the output layer's `width` channels is for, counted along the rows. channels: which of
    them every element of the latents [B, C, ..., H, W] comes from."""
    pixels = channels[0].reshape(channels.shape[1], -1).long()
    groups, seen = torch.full((width,), -1, dtype=torch.long), {}
    corner = channels[0, 0].long()
    # Down the first patches: whole latents have too many pixels for a loop.
    reach = [min(n, 64) for n in corner.shape[-2:]]
    index = torch.arange(corner.numel()).reshape(corner.shape)[..., :reach[0], :reach[1]].flatten()
    for i in index.tolist():
        members = tuple(sorted(pixels[:, i].tolist()))
        if members not in seen:
            seen[members] = len(seen)
            for member in members:
                if not 0 <= member < width or groups[member] >= 0:
                    raise ValueError('the output layer does not give whole patches of the latents')
                groups[member] = seen[members]
    if (groups < 0).any():
        raise ValueError('some channels of the output layer do not reach the latents')
    return groups


class MixtureHead(nn.Module):
    """In the place of a model's output layer `original` (Linear, or Conv2d of a UNet), with that layer's weights as the start of
    every component. pixels: how many pixels of the latents one of its tokens holds. modulation: the Linear that makes the last
    norm's shift and scale; what goes into it says how wide the components are. None: one width for all. pixels_first: its channels
    go through all of one pixel before the next, not the other way round.

    mode 'plain': the mixture's mean, which is what an ordinary sampler or loss takes. 'mixture': around() gives all of it.
    'original': the layer as it was."""

    def __init__(self, original, components, pixels, modulation=None, pixels_first=False, dtype=torch.float32):
        super().__init__()
        self._how = {key: getattr(original, key) for key in ('stride', 'padding', 'dilation', 'groups') if hasattr(original, key)}
        self.width = original.weight.shape[0]
        if self.width % pixels:
            raise ValueError(f'the output layer has {self.width} channels, which are not {pixels} pixels')
        self.conv = original.weight.ndim == 4
        self.components, self.pixels = components, pixels
        self.layers = _Layers(original, components, pixels, modulation.weight.shape[1] if modulation is not None else None, dtype)
        # Which pixel each channel is for.
        channel = torch.arange(self.width)
        self.register_buffer('groups', channel // (self.width // pixels) if pixels_first else channel % pixels, persistent=False)
        self.mode = 'plain'
        self._condition = self._kept = None
        if modulation is not None:
            modulation.register_forward_pre_hook(lambda module, args: self.watch(args[0]))

    @classmethod
    def of_file(cls, state, layer, components, pixels, pixels_first):
        """With the trained weights of a file, for this output layer of ComfyUI's, whose own weights are left alone: they may be
        anywhere. A ValueError if they are not of the same size."""
        rows, *rest = state['means.weight'].shape
        shape, own = (rows // components, *rest), tuple(layer.weight.shape)
        if shape != own:
            raise ValueError(f'it is for an output layer of {shape}, and this model has one of {own}')
        stand_in = nn.Module()
        stand_in.weight, stand_in.bias = torch.zeros(1).expand(shape), None
        for key in ('stride', 'padding', 'dilation', 'groups'):
            if hasattr(layer, key):
                setattr(stand_in, key, getattr(layer, key))
        head = cls(stand_in, components, pixels, None, pixels_first)
        head.take(state)
        return head

    def spread(self, noise=0.05, generator=None):
        """The start of a training, the same on every GPU. The components are set apart a little: alike, they would all learn the
        same. One offset for a component and a channel of the latents."""
        channels = self.width // self.pixels
        offsets = torch.randn(self.components, channels, generator=generator) * noise
        # Which of its pixel's channels each one is.
        rank = torch.zeros(self.width, dtype=torch.long)
        for group in range(self.pixels):
            rank[self.groups.cpu() == group] = torch.arange(channels)
        with torch.no_grad():
            bias = self.layers.means.bias
            bias += offsets[:, rank].flatten().to(bias)
            for inner in self.layers.logstds[:-1]:
                limit = math.sqrt(6 / sum(inner.weight.shape))
                inner.weight.copy_((torch.rand(inner.weight.shape, generator=generator) * 2 - 1) * limit)

    def tensors(self):
        """{name: parameter} of what is trained."""
        return {name: p for name, p in self.layers.named_parameters() if not name.startswith('original.')}

    def take(self, state):
        """The trained weights of a file, frozen."""
        def weights(name):
            return _Weights(state[f'{name}.weight'], state[f'{name}.bias'], torch.float32)
        layers = self.layers
        layers.means, layers.logweights = weights('means'), weights('logweights')
        layers.logstds = nn.ModuleList(weights(f'logstds.{i}') for i in range(2) if f'logstds.{i}.weight' in state)
        self.requires_grad_(False)

    @property
    def original(self):
        return self.layers.original

    @property
    def weight(self):
        return self.original.weight

    @property
    def bias(self):
        return self.original.bias

    def watch(self, condition):
        """What goes into the modulation, before each forward."""
        if self.mode != 'original':
            self._condition = condition.detach()

    def forward(self, x, *args, **kwargs):
        if self.mode == 'original':
            return self.layers(x, None, 'original', self._how)
        if self.mode == 'channels':
            self.layers(x, None, 'channels', self._how)
            shape = (*x.shape[:-1], self.width)
            channel = torch.arange(self.width, dtype=torch.float64, device=x.device)
            return (channel.view(-1, 1, 1).expand(len(x), -1, *x.shape[2:]) if self.conv else channel.expand(shape)) + 1
        with torch.autocast(x.device.type, enabled=False):
            condition, self._condition = self._condition, None
            means, logweights, logstd = self.layers(x, condition, 'mixture', self._how)
            if self.conv:
                means, logweights = means.movedim(1, -1), logweights.movedim(1, -1)
            means = means.unflatten(-1, (self.components, self.width)).float()
            logweights = logweights.unflatten(-1, (self.components, self.pixels)).float()[..., self.groups]
            if self.mode == 'plain':
                y = (logweights.softmax(-2) * means).sum(-2)
                return y.movedim(-1, 1) if self.conv else y
            # The layers after this one lay the values out as an image. They get the number of each value instead, and around()
            # puts the values where the numbers come out.
            self._kept = means, logweights, logstd
            numbers = torch.arange(1, means[..., 0, :].numel() + 1, dtype=torch.float64, device=x.device)
            numbers = numbers.reshape(means[..., 0, :].shape)
            return numbers.movedim(-1, 1) if self.conv else numbers

    def around(self, forward):
        """`forward`, the function of the layers from the last norm to the output: in the mode 'mixture' it gives [B, 2K + 1, ...]:
        the components' values, their logarithmic weights and the logarithm of their width, each as the output is laid out."""
        def run(*args, **kwargs):
            out = forward(*args, **kwargs)
            if self.mode != 'mixture':
                return out
            out = out if torch.is_tensor(out) else out[0]
            (means, logweights, logstd), self._kept = self._kept, None
            sign = -1.0 if out.flatten()[0] < 0 else 1.0
            index = (out.detach() * sign).round().long() - 1
            count = means[..., 0, :].numel()
            exact = out.dtype == torch.float64 or (out.dtype == torch.float32 and count < 2 ** 24)
            if not exact or bool(((index < 0) | (index >= count) | (out.detach() * sign != index + 1)).any()):
                raise ValueError('the layers after the output layer change its values, so a mixture cannot pass through them')
            flat = index.flatten()

            def place(values):
                """[..., K, width] -> [B, K, *output]"""
                values = values.movedim(-2, 0).flatten(1)[:, flat]
                return values.unflatten(1, index.shape).movedim(0, 1)
            width = logstd.view(-1, 1, *[1] * (index.ndim - 1)).expand(-1, 1, *index.shape[1:])
            return torch.cat([sign * place(means), place(logweights), width], 1)
        return run

    def mean_of(self, mixture):
        """What the mode 'plain' gives, from what around() gave."""
        means, logweights = mixture[:, :self.components], mixture[:, self.components:2 * self.components]
        return (logweights.softmax(1) * means).sum(1)


class _Layers(nn.Module):
    """The parameters of a MixtureHead. DeepSpeed's ZeRO-3 takes every forward to use the same parameters in the same order, and
    gathers them for the backward when it reaches what a module returned: so all are in one module, called once in any mode."""

    def __init__(self, original, components, pixels, conditions, dtype):
        super().__init__()
        self._z3_leaf = True
        self.original = original
        weight, bias = _values(original.weight), getattr(original, 'bias', None)
        width, *rest = weight.shape
        self.means = _Weights(weight.repeat(components, *[1] * len(rest)),
                              torch.zeros(components * width) if bias is None else _values(bias).repeat(components), dtype)
        self.logweights = _Weights(torch.zeros(components * pixels, *rest), torch.zeros(components * pixels), dtype)
        self.logstds = nn.ModuleList()
        if conditions is not None:
            # spread() draws its weights.
            self.logstds.append(_Weights(torch.zeros(LOGSTD_WIDTH, conditions), torch.zeros(LOGSTD_WIDTH), dtype))
        self.logstds.append(_Weights(torch.zeros(1, LOGSTD_WIDTH if conditions is not None else 1),
                                     torch.full((1,), math.log(0.05)), dtype))

    def forward(self, x, condition, mode, how):
        if mode == 'original':
            return self.original(x)
        if mode == 'channels':
            return x
        x = x.to(self.means.weight.dtype)
        apply = F.conv2d if how else F.linear
        means, logweights = (apply(x, layer.weight, layer.bias, **how) for layer in (self.means, self.logweights))
        if len(self.logstds) == 1:
            # Tokens [N, C] of one picture have no rows.
            return means, logweights, self.logstds[0].bias.expand(len(x) if x.ndim > 2 else 1)
        inner, outer = self.logstds
        condition = condition.reshape(len(condition), -1, condition.shape[-1]).mean(1).to(inner.weight)
        hidden = F.silu(F.linear(condition, inner.weight, inner.bias))
        return means, logweights, F.linear(hidden, outer.weight, outer.bias).flatten()


class _Weights(nn.Module):
    """A weight and a bias. Not an nn.Linear: nothing that converts the Linears of a model should find it."""

    def __init__(self, weight, bias, dtype):
        super().__init__()
        self.weight = nn.Parameter(weight.to(dtype, copy=True))
        self.bias = nn.Parameter(bias.to(dtype, copy=True))


def _values(weight):
    if hasattr(weight, 'dequantize') and not weight.is_floating_point():
        weight = weight.dequantize()
    return weight.detach().float().cpu()


def resolve(root, path):
    module = root
    for name in path.split('.'):
        module = module[int(name)] if name.isdigit() and hasattr(module, '__getitem__') else getattr(module, name)
    return module


def put_in_place(root, path, module):
    """Set the submodule at `path`; returns the one that was there."""
    *parents, name = path.split('.')
    parent = resolve(root, '.'.join(parents)) if parents else root
    before = resolve(root, path)
    if name.isdigit() and hasattr(parent, '__setitem__'):
        parent[int(name)] = module
    else:
        setattr(parent, name, module)
    return before
