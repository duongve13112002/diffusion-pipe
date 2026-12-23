"""Two networks trained by one DeepSpeed engine.

The auxiliary ('fake') network of [turbo] method = 'dmd' has the student's layers and starts from the same weights. Its trained
weights, its optimizer and the counters of its steps take the place of the student's while it is trained or asked, so the GPU
holds one engine, one frozen base and two sets of trained weights. The result is bit for bit that of two engines
(test/test_turbo_twin.py)."""

import contextlib

import torch

CHUNK = 1 << 24
MISSING = object()


@torch.no_grad()
def exchange(a, b, chunk=CHUNK):
    """The contents of two tensors, in place. They may be on different devices."""
    a, b = a.detach().view(-1), b.detach().view(-1)
    for start in range(0, a.numel(), chunk):
        x, y = a[start:start + chunk], b[start:start + chunk]
        kept = x.clone()
        x.copy_(y)
        y.copy_(kept)


class ParamWeights:
    """No ZeRO: the tensors behind the trained parameters change places. Nothing else points at them, but for block swapping,
    which moves some to the CPU: by_content."""

    def __init__(self, engine, params, by_content=False):
        self.params, self.by_content = params, by_content

    def copy(self):
        return [p.data.clone() for p in self.params]

    def swap(self, spare):
        for i, p in enumerate(self.params):
            if self.by_content:
                exchange(p.data, spare[i])
            else:
                p.data, spare[i] = spare[i], p.data


class Zero2Weights:
    """The fp32 partitions by content (the optimizer's state is keyed by those tensors); the replicated weights are made
    from them again, as after a step."""

    def __init__(self, engine, params, by_content=False):
        self.zero = engine.optimizer

    def tensors(self):
        return self.zero.single_partition_of_fp32_groups

    def copy(self):
        return [t.detach().clone() for t in self.tensors()]

    def swap(self, spare):
        for mine, other in zip(self.tensors(), spare):
            exchange(mine, other)
        self.zero.update_lp_params()


class Zero3Weights(Zero2Weights):
    def tensors(self):
        return self.zero.fp32_partitioned_groups_flat

    @torch.no_grad()
    def swap(self, spare):
        # Small parameters stay gathered after a step or a forward: they would keep the other network's values.
        self.zero.parameter_offload.partition_all_parameters()
        for mine, other in zip(self.tensors(), spare):
            exchange(mine, other)
        for low, master in zip(self.zero.fp16_partitioned_groups_flat, self.tensors()):
            # The same tensor when the weights are in the master dtype already.
            low.data.copy_(master.data)


class QuietThroughput:
    """The engine's forward and step run DeepSpeed's throughput timer, which prints every steps_per_print steps."""

    def start(self):
        pass

    def stop(self, **kwargs):
        pass


class Twin:
    """The second network of `engine`. optimizer: built over the same parameters in the same groups as the student's, before
    ZeRO sharded them, and never stepped yet. ATTRIBUTES: what of the engine belongs to one of the two."""

    ATTRIBUTES = ('global_steps', 'global_samples', 'skipped_steps', 'micro_steps', 'lr_scheduler', 'timers', 'tput_timer',
                  'nonfinite_guard', 'loss_scaler', 'last_grad_norm', 'measure_grad_norm', '_global_grad_norm',
                  '_step_applied', 'agg_train_loss')

    def __init__(self, engine, params, optimizer, scheduler=None, guard=None, scaler=None, model=None,
                 by_content=False):
        from deepspeed.utils.timer import NoopTimer
        from utils.zero_engine import ZeroEngine
        self.engine = engine
        self.model = model
        self.stage = engine.zero_optimization_stage() if isinstance(engine, ZeroEngine) else 0
        self.weights = {0: ParamWeights, 2: Zero2Weights, 3: Zero3Weights}[self.stage](engine, params, by_content)
        if self.stage:
            attach_to_partitions(engine.optimizer, optimizer)
        self.optimizer = optimizer
        self.spare = self.weights.copy()
        self.guard, self.scaler, self.scheduler = guard, scaler, scheduler
        self.other = {'global_steps': 0, 'global_samples': 0, 'skipped_steps': 0, 'micro_steps': 0,
                      'lr_scheduler': scheduler, 'timers': NoopTimer(), 'tput_timer': QuietThroughput(),
                      'nonfinite_guard': guard, 'loss_scaler': scaler}
        self.active = False
        self.printing = None

    def num_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.spare)

    @torch.no_grad()
    def restart(self):
        """The student's weights as they are now."""
        for mine, fresh in zip(self.spare, self.weights.copy()):
            mine.copy_(fresh)

    def _swap(self):
        engine = self.engine
        self.weights.swap(self.spare)
        holder = engine.optimizer if self.stage else engine
        holder.optimizer, self.optimizer = self.optimizer, holder.optimizer
        for name in self.ATTRIBUTES:
            mine, other = vars(engine).get(name, MISSING), self.other.get(name, MISSING)
            self.other[name] = mine
            if other is MISSING:
                vars(engine).pop(name, None)
            else:
                setattr(engine, name, other)
        if self.model is not None:
            # The loss function reads it there.
            self.model.loss_scaler = getattr(engine, 'loss_scaler', None)
        engine._config.steps_per_print, self.printing = self.printing, engine._config.steps_per_print
        engine.reset_activation_shape()

    @contextlib.contextmanager
    def in_place(self):
        """The second network in the place of the student."""
        assert not self.active
        self.active = True
        self._swap()
        try:
            yield self.engine
        finally:
            self._swap()
            self.active = False

    def state_dict(self):
        """This rank's share: its partitions with ZeRO, its stage's parameters without."""
        with self._grouped():
            optimizer = self.optimizer.state_dict()
        return {'weights': [t.detach().cpu().clone() for t in self.spare], 'optimizer': optimizer,
                'counters': {k: self.other[k] for k in ('global_steps', 'global_samples', 'skipped_steps', 'micro_steps')},
                'guard': self.guard.state_dict() if hasattr(self.guard, 'state_dict') else None,
                'scaler': self.scaler.state_dict() if hasattr(self.scaler, 'state_dict') else None,
                'scheduler': self.scheduler.state_dict() if hasattr(self.scheduler, 'state_dict') else None}

    def fits(self, state):
        return [tuple(t.shape) for t in state['weights']] == [tuple(t.shape) for t in self.spare]

    def load_state_dict(self, state, optimizer=True, groups=True):
        """groups: with the settings of its parameter groups, not those the optimizer was built with."""
        for mine, saved in zip(self.spare, state['weights'], strict=True):
            mine.copy_(saved)
        if not optimizer:
            return
        with self._grouped():
            mine = [{key: value for key, value in group.items() if key != 'params'} for group in self.optimizer.param_groups]
            self.optimizer.load_state_dict(state['optimizer'])
            if not groups:
                for group, own in zip(self.optimizer.param_groups, mine):
                    group.update(own)
        for holder, name in ((self.guard, 'guard'), (self.scaler, 'scaler'), (self.scheduler, 'scheduler')):
            if state.get(name) is not None and hasattr(holder, 'load_state_dict'):
                holder.load_state_dict(state[name])
        self.other.update(state['counters'])

    @contextlib.contextmanager
    def _grouped(self):
        """ZeRO-3 leaves the groups of the optimizer it wraps empty between steps; their parameters are what
        state_dict() names the state by."""
        if self.stage != 3:
            yield
            return
        zero = self.engine.optimizer
        for i, flat in enumerate(zero.fp32_partitioned_groups_flat):
            self.optimizer.param_groups[zero.sub_group_to_group_id[i]]['params'].append(flat)
        try:
            yield
        finally:
            for group in self.optimizer.param_groups:
                group['params'] = []


def attach_to_partitions(zero, optimizer):
    """What DeepSpeed's own init does to the optimizer it wraps: its groups hold this rank's flat fp32 partitions."""
    assert not optimizer.state
    assert len(optimizer.param_groups) == len(zero.optimizer.param_groups)
    if hasattr(zero, 'single_partition_of_fp32_groups'):
        for group, flat in zip(optimizer.param_groups, zero.single_partition_of_fp32_groups):
            group['params'] = [flat]
    else:
        for group in optimizer.param_groups:
            group['params'] = []
