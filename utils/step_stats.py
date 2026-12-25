"""How large each optimizer step is, for the training log.

train/grad_norm is the norm of the whole model's gradient before clipping (the one
gradient_clipping compares against), and train/grad_clipped is 1 on the steps it clipped, so its
average over a window is the share of clipped steps. train/update_norm is the norm of the change
the step made to the trained weights, and train/update_ratio that norm over the weights' norm
before the step: the share of the weights one step moves, which is what the learning rate
controls in the end.

Every rank calls before_step and after_step on the same steps: both norms are summed over the
pipeline's stages. Global rank 0 logs what after_step returns.
"""

from collections import deque

import torch
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from tensorboard.compat.proto.summary_pb2 import Summary

from utils.patches import counts_in_norm, norms_of

GROUP_BYTES = 256 << 20


def step_timing(seconds, batch_size, parts=None):
    """train/step_time and train/samples_per_sec of one step from its wall-clock seconds, which cover everything the
    step does, and the seconds of its parts: batch_time (reading the batches and what is encoded or prepared with them;
    make_time with [rl] and [turbo]), teacher_time (the [teacher] on a pipeline) and train_time (train_batch)."""
    seconds = max(float(seconds), 1e-9)
    return {'train/step_time': seconds, **{f'train/{name}': value for name, value in sorted((parts or {}).items())},
            'train/samples_per_sec': batch_size / seconds}


def write_scalars(tb_writer, scalars, x_axis):
    """Every scalar of a step in one Tensorboard event, where add_scalar writes an event for each."""
    tb_writer.file_writer.add_summary(
        Summary(value=[Summary.Value(tag=name, simple_value=float(value)) for name, value in scalars.items()]), x_axis)


class StepStats:
    def __init__(self, engine, log_update_norm, gradient_release=False):
        self.engine = engine
        self.log_update_norm = log_update_norm
        self.max_norm = engine.gradient_clipping()
        # Gradient release steps each parameter during backward and frees its gradient: none is
        # left to measure when the step ends.
        self.measure_grad_norm = not gradient_release
        # Each weight once: a tied layer's copies on later stages are left out, as in the norm.
        self.params = [p for p in engine.module.parameters() if p.requires_grad and counts_in_norm(p, engine.mpu)]
        self.snapshot = None

    def before_step(self, measure):
        self.engine.measure_grad_norm = measure and self.measure_grad_norm
        self.engine.last_grad_norm = None
        if measure and self.log_update_norm:
            self.snapshot = [p.detach().clone() for p in self.params]

    @staticmethod
    def _groups(tensors):
        """Which tensors to measure together: those on one device, GROUP_BYTES in float32 at the most (or a single larger one),
        as the measuring keeps two float32 copies of them."""
        groups, room = {}, {}
        for i, tensor in enumerate(tensors):
            size = 4 * tensor.numel()
            if size > room.get(tensor.device, -1):
                groups.setdefault(tensor.device, []).append([])
                room[tensor.device] = GROUP_BYTES
            groups[tensor.device][-1].append(i)
            room[tensor.device] -= size
        return [group for on_device in groups.values() for group in on_device]

    def after_step(self):
        stats = {}
        norm = self.engine.last_grad_norm
        if norm is not None and self.measure_grad_norm:
            norm = float(norm.reshape(-1)[0])
            stats['train/grad_norm'] = norm
            if self.max_norm > 0:
                stats['train/grad_clipped'] = float(norm > self.max_norm)
        if self.snapshot is not None:
            snapshot, self.snapshot = self.snapshot, None
            sums = torch.zeros(2, dtype=torch.float64, device=get_accelerator().current_device_name())
            for group in self._groups(snapshot):
                old = [snapshot[i].float() for i in group]
                # A swapped block's weights may have moved to another device since.
                change = [self.params[i].detach().to(o.device, torch.float32, copy=True) for i, o in zip(group, old)]
                torch._foreach_sub_(change, old)
                for n, tensors in enumerate((change, old)):
                    sums[n] += torch.stack(norms_of(tensors)).double().square().sum().to(sums)
            dist.all_reduce(sums, group=self.engine.grid.get_model_parallel_group())
            update, weight = sums.sqrt().tolist()
            stats['train/update_norm'] = update
            stats['train/update_ratio'] = update / weight if weight > 0 else 0.0
        return stats


class LossAverage:
    """The loss averaged over the last `window` steps, and over the epoch so far.

    One step's loss says little about where training is heading: each step draws its own timesteps
    and noise, and the loss depends on those more than on the weights. The average over a window
    of steps follows the trend. Every rank sees the same loss (the pipeline engine averages it over
    the data-parallel ranks and broadcasts it to every stage), so every rank keeps the same state,
    and the checkpoint carries it: a resumed run goes on with the same averages.
    """

    def __init__(self, window):
        self.recent = deque(maxlen=window)
        self.epoch_sum = 0.0
        self.epoch_steps = 0
        self.by_kind = {}

    def add(self, loss, kind=None):
        """`kind`: which kind of batch the step had, in a run with several (PipelineDataLoader.kind). Each kind has an
        average of its own, over its last `window` steps: their losses are not on one level, and the common average
        moves with the mix as much as with the training. Only the ranks that load batches know the kind."""
        self.recent.append(loss)
        if kind is not None:
            self.by_kind.setdefault(kind, deque(maxlen=self.recent.maxlen)).append(loss)
        self.epoch_sum += loss
        self.epoch_steps += 1

    def average(self):
        # Empty when every step so far was skipped by the non-finite step guard.
        return sum(self.recent) / len(self.recent) if self.recent else float('nan')

    def averages_by_kind(self):
        """{'train/loss_avg_<kind>': average}, empty in a run with one kind of batch."""
        return {f'train/loss_avg_{kind}': sum(losses) / len(losses) for kind, losses in sorted(self.by_kind.items())}

    def end_epoch(self):
        average = self.epoch_sum / self.epoch_steps if self.epoch_steps else float('nan')
        self.epoch_sum = 0.0
        self.epoch_steps = 0
        return average

    def state_dict(self):
        return {'recent': list(self.recent), 'epoch_sum': self.epoch_sum, 'epoch_steps': self.epoch_steps,
                'by_kind': {kind: list(losses) for kind, losses in self.by_kind.items()}}

    def load_state_dict(self, state):
        # With a smaller window than the run had, the newest losses.
        self.recent = deque(state['recent'], maxlen=self.recent.maxlen)
        # A checkpoint from before the averages by kind has none.
        self.by_kind = {kind: deque(losses, maxlen=self.recent.maxlen)
                        for kind, losses in state.get('by_kind', {}).items()}
        self.epoch_sum = state['epoch_sum']
        self.epoch_steps = state['epoch_steps']
