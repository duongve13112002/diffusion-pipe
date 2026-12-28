"""The feature loss of a loop distillation: after a group of passes that ends where one of the original's blocks does, the hidden
states are compared with those the original has there.

TinyLoop (arXiv:2612.10823, Table 4) reaches FID 2.76 with the data loss, the teacher's output and these features, and its runs
without either the data or the features diverged.

A LoopTap is a layer of its own in the chain, right after the block's, so it is never recomputed by activation checkpointing.
Its loss does not travel to the last stage: the gradient with respect to the hidden states is computed at once and added on the
way back, which is what the sum of the losses would have given them.
"""

import collections

import torch
from torch import nn

from utils.stream_loss import StreamMetrics

NAME = 'loop_feature_loss'


class _AddGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, gradient):
        ctx.gradient = gradient
        return hidden.view_as(hidden)

    @staticmethod
    def backward(ctx, gradient):
        added, ctx.gradient = ctx.gradient, None
        return gradient + added.to(gradient.dtype), None


@torch.no_grad()
def feature_loss(hidden, target):
    """(loss, its gradient with respect to `hidden`): the squared error over the target's own variance, both over the elements
    within two standard deviations of the target's mean. The few channels of a transformer whose values are tens of times the
    others' would be all there is to the loss without that (TinyLoop's code leaves them out the same way)."""
    target = target.float()
    centred = target - target.mean()
    inside = centred.abs() <= 2 * centred.square().mean().sqrt()
    scale = (centred.square() * inside).sum().clamp_min(torch.finfo(torch.float32).tiny)
    difference = (hidden.float() - target) * inside
    return difference.square().sum() / scale, difference * (2 / scale)


class Features:
    """What the teacher's layers put down and the student's taps take, a queue a tap: both run the micro batches of a step in the
    same order. One of a rank, which with several stages runs the teacher's part that its own taps need."""

    def __init__(self, weight, count, scale=lambda: 1.0):
        self.weight = weight        # of the mean over all taps of the model
        self.count = count
        self.scale = scale          # what the engine multiplies the loss with before its backward
        self.queues = collections.defaultdict(collections.deque)
        self.expected = lambda: True
        self.skips = lambda entries: False      # a batch the teacher cannot be compared on, by what the student's layers hand on
        self.metrics = StreamMetrics([NAME])

    @property
    def active(self):
        return self.weight > 0 and self.count > 0

    def listen(self, layer, key, state):
        """Keeps what `layer` of the teacher gives in the entries `state` of its output, for the tap `key`."""
        def keep(module, args, output):
            entries = (output,) if torch.is_tensor(output) else output
            # Copies: the next layer may write into its input.
            self.queues[key].append([entries[i].detach().clone() for i in state])
        return layer.register_forward_hook(keep)

    def clear(self):
        self.queues.clear()


class LoopTap(nn.Module):
    """A layer without weights after the last pass of a group. Always in the chain of a run with a [teacher], also with
    feature_weight = 0, so the numbers of the layers in a checkpoint do not depend on that."""

    def __init__(self, features, key, state):
        super().__init__()
        self.__dict__['features'] = features
        self.key = key
        self.state = state

    @torch.compiler.disable
    def forward(self, inputs):
        features = self.features
        if not (features.active and self.training and torch.is_grad_enabled()):
            return inputs
        entries = (inputs,) if torch.is_tensor(inputs) else tuple(inputs)
        queue = features.queues[self.key]
        if features.skips(entries):
            # As the second pipeline the teacher runs for it all the same.
            if queue:
                queue.popleft()
            return inputs
        if not queue:
            if features.expected():
                raise RuntimeError(f'[loop]: the original gave no hidden states for {self.key}: its layers did not run for this micro batch')
            return inputs
        targets = queue.popleft()
        out, total = list(entries), 0.0
        # A state without elements (the audio of an LTX-2 that gets images) is none.
        compared = [(i, target) for i, target in zip(self.state, targets) if target.numel()]
        share = features.weight / (features.count * max(len(compared), 1))
        for i, target in compared:
            hidden = entries[i]
            if hidden.shape != target.shape:
                raise RuntimeError(f'[loop]: the hidden states {tuple(hidden.shape)} after {self.key} do not match those of the original, '
                                   f'{tuple(target.shape)}')
            loss, gradient = feature_loss(hidden.detach(), target.to(hidden.device))
            total = total + loss / len(compared)
            if hidden.requires_grad:
                out[i] = _AddGradient.apply(hidden, gradient.mul_(share * features.scale()).to(hidden.dtype))
        features.metrics.record({NAME: total})
        return out[0] if torch.is_tensor(inputs) else tuple(out)

    def extra_repr(self):
        return f'after {self.key}'
