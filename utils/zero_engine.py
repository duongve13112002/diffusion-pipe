"""ZeRO-2 and ZeRO-3 training: a DeepSpeed engine without pipeline parallelism.

DeepSpeed's PipelineEngine refuses ZeRO-2 and ZeRO-3 ("incompatible with pipeline parallelism"), and train.py builds a
ManualPipelineModule for every model. With `[zero] stage = 2` or `3` the same module (the model's layers, run one
after the other, with the model's loss function and activation checkpointing) goes into a plain DeepSpeedEngine
instead: the data-parallel ranks shard the gradients and the optimizer state (stage 2) and the parameters too
(stage 3), and no rank holds a pipeline stage of its own.

ZeroEngine gives that engine the parts of PipelineEngine's interface the rest of the trainer reads: train_batch,
eval_batch, the grid, is_first_stage / is_last_stage (a single stage is both), the micro batch count.
"""

import contextlib

import deepspeed
import torch
import torch.distributed as dist
from deepspeed.runtime.engine import DeepSpeedEngine

ZERO_STAGES = (2, 3)


def is_partitioned(p):
    """True for a parameter ZeRO-3 shards: its .data is empty until it is gathered."""
    return hasattr(p, 'ds_id')


def gathered(params, modifier_rank=None):
    """Context in which the ZeRO-3 parameters among `params` hold their full values on every rank (a collective:
    every rank must enter it with the same list). Does nothing for ordinary parameters. With modifier_rank, what
    that rank writes to them is kept (and broadcast) when the context ends."""
    partitioned = [p for p in params if is_partitioned(p)]
    if not partitioned:
        return contextlib.nullcontext()
    return deepspeed.zero.GatheredParameters(partitioned, modifier_rank=modifier_rank)


class ZeroEngine(DeepSpeedEngine):
    """A DeepSpeedEngine over a one-stage ManualPipelineModule, with the pipeline engine's batch interface."""

    is_pipe_parallel = False
    is_data_parallel = True
    num_stages = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The module's own topology: one pipeline stage, every rank a data-parallel replica of it.
        self.grid = self.module.mpu()
        self.dp_world_size = self.grid.get_data_parallel_world_size()
        self.agg_additional_losses = None

    @property
    def micro_batches(self):
        return self.gradient_accumulation_steps()

    def is_first_stage(self):
        return True

    def is_last_stage(self):
        return True

    def reset_activation_shape(self):
        pass

    def _load_micro_batch(self, batch):
        """(inputs, labels) of one micro batch on this rank's device, as PipelineEngine's LoadMicroBatch does."""
        features, labels = batch
        if torch.is_tensor(features):
            inputs = features.clone().detach().to(self.device)
        else:
            inputs = tuple(x.clone().detach().to(self.device) for x in features)
        if torch.is_tensor(labels):
            labels = labels.to(self.device)
        elif isinstance(labels, (tuple, list)):
            labels = tuple(x.to(self.device).detach() for x in labels)
        return inputs, labels

    def _mean_over_data_parallel(self, loss):
        loss = loss.detach().float().clone()
        dist.all_reduce(loss, group=self.grid.get_data_parallel_group())
        return loss / self.dp_world_size

    def train_batch(self, data_iter):
        """One optimizer step over gradient_accumulation_steps micro batches pulled from data_iter. Returns the loss
        averaged over them and over the data-parallel ranks."""
        if not torch.is_grad_enabled():
            raise RuntimeError('train_batch() requires gradients enabled. Use eval_batch() instead.')
        self.module.train()
        total = None
        steps = self.gradient_accumulation_steps()
        for _ in range(steps):
            inputs, labels = self._load_micro_batch(next(data_iter))
            outputs = self(inputs)
            loss = self.module.loss_fn(outputs, labels)
            if not isinstance(loss, torch.Tensor):
                raise TypeError(f'the loss function returned {type(loss).__name__}, a tensor is needed with ZeRO')
            total = loss.detach().float() if total is None else total + loss.detach().float()
            self.backward(loss)
            self.step()
        with torch.no_grad():
            return self._mean_over_data_parallel(total / steps)

    def eval_batch(self, data_iter, return_logits=False, compute_loss=True, reduce_output='avg', bcast_loss=True,
                   num_micro_batches=None):
        """The module's loss (compute_loss) or outputs over num_micro_batches micro batches, without gradients."""
        self.module.eval()
        count = self.gradient_accumulation_steps() if num_micro_batches is None else num_micro_batches
        results = []
        with torch.no_grad():
            for _ in range(count):
                inputs, labels = self._load_micro_batch(next(data_iter))
                outputs = self(inputs)
                results.append(self.module.loss_fn(outputs, labels).detach().float() if compute_loss else outputs)
        if not compute_loss:
            return results
        loss = torch.stack(results).mean()
        return self._mean_over_data_parallel(loss) if bcast_loss else loss
