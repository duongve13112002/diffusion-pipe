"""What a run that makes its own training items needs from the engine: forwards without gradients between the optimizer steps, a
copy of the weights that takes their place, and the way of the items to both ends of the pipeline. [rl] (utils/rl/run.py) and
[turbo] (utils/turbo/run.py) are such runs."""

import collections
import contextlib

import torch
import torch.distributed as torch_dist

from utils import fp8_training
from utils.common import all_ok, empty_cuda_cache
from utils.isolate_rng import isolate_rng
from utils.preview import (Decoding, FailedElsewhere, Interrupted, StageForwards, _EmaWeights, _object_device,
                           sampling_noise_levels)
from utils.step_timing import phase


class WeightCopy:
    """A copy of the trained weights that can take their place for a while. Data-parallel rank 0 of each pipeline stage holds
    it, on the CPU, and hands it to the others when it is needed."""

    def __init__(self, engine, pipeline_model, is_adapter, dtype=None):
        self.is_adapter = is_adapter
        self.dtype = dtype
        self.shadow = {}
        self.swap = _EmaWeights(self, pipeline_model, engine)
        self.follow(0.0)

    def wait(self):
        """Its updates are done when follow() returns."""

    @torch.no_grad()
    def follow(self, decay):
        """copy = decay * copy + (1 - decay) * weights."""
        from utils.zero_engine import gathered
        error = None
        for key, p in self.swap.params.items():
            with gathered([p]) if self.swap.partitioned else contextlib.nullcontext():
                if not self.swap.holds or error is not None:
                    continue
                try:
                    value = p.detach().to('cpu', self.dtype or p.dtype, copy=True)
                    self.shadow[key] = value if decay == 0 else self.shadow[key].lerp_(value, 1 - decay)
                except Exception as e:  # noqa: BLE001
                    error = e
        all_ok(error)

    def num_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.shadow.values())

    @contextlib.contextmanager
    def in_place(self):
        """The copy in the place of the weights inside, and the very same weights as before afterwards."""
        self.swap.put()
        try:
            yield
        except Interrupted:
            self.swap.restore()
            raise
        # Any other error ends the run, and the other GPUs may not get here: restore() waits for them.
        self.swap.restore()


class Rollouts(StageForwards, Decoding):
    """Needs self.model, self.block_swap, self.disable_block_swap and _attach(). A subclass says what the layers and the loss get for an item:
    _features(*item) and _label(*item)."""

    def _branch(self, branch, step, fresh):
        return self.model.rl_branch(branch, step, fresh)

    def _forward(self, features, *command):
        with fp8_training.step_scope(training=False):
            return super()._forward(features, *command)

    def _one(self, features, branch, step, fresh):
        """One forward, on the first stage."""
        self._in_forward = True
        if self.together:
            self._last = features, branch, step, fresh
        prediction = self._run(features, branch, step, fresh)
        self._in_forward = False
        return prediction

    def _phase(self, work):
        """work() on the first stage of every replica, with the other stages running its forwards. Returns when every rank is
        done; an error on one is raised on all."""
        self._in_forward, self._last = False, None
        result, error = None, None
        try:
            if self.first:
                result = work()
                self._command(None)
            else:
                self._follow()
        except (Interrupted, FailedElsewhere) as stopped:
            if isinstance(stopped, Interrupted):
                raise
        except Exception as e:  # noqa: BLE001
            if not self.first or (self._in_forward and (self.together or self.stages > 1)):
                # The other GPUs are in the middle of the same forward: nothing brings them back.
                raise
            error = e
            self._command(None)
        while True:
            stop, busy, failed = self._tick(False, failed=error is not None)
            if stop:
                raise Interrupted()
            if not busy:
                break
            if self.together and not failed:
                # The others gather each layer's weights from this GPU too, so it has to run the forward with them.
                self._forward(*self._last)
        all_ok(error)
        return result

    @contextlib.contextmanager
    def _sampling(self, weights=None):
        """Forwards outside a training step, with these weights (None: the model's). Nothing in here changes the training."""
        module = self.engine.module
        was_training = module.training
        # The blocks that come back to the GPU need what the pass before left in the allocator's cache. Without block swap that
        # memory is used again as it is: a collection costs a third of a second, and there are up to six per optimizer step.
        if self.block_swap:
            empty_cuda_cache()
        self.model.prepare_block_swap_inference(disable_block_swap=self.disable_block_swap)
        try:
            with torch.no_grad(), isolate_rng(), sampling_noise_levels(self.model):
                module.eval()
                with weights.in_place() if weights is not None else contextlib.nullcontext():
                    yield
        finally:
            module.train(was_training)
            if self.block_swap:
                empty_cuda_cache()
            self.model.prepare_block_swap_training()

    @contextlib.contextmanager
    def _making_inputs(self):
        with torch.no_grad(), isolate_rng(), sampling_noise_levels(self.model):
            yield

    def _hand_out(self, items, count):
        """The micro batches of an optimizer step, as get_micro_batches_for_step gives them. items: `count` of them on the
        first stage of a replica; the labels go from there to the last one."""
        if self.stages == 1:
            return self._micro_batches(items)
        # All of them before the step: its own sends and receives go between the same GPUs. One at a time: each passes
        # through the memory of both.
        grid = self.engine.grid
        if self.first:
            for item in items:
                with self._making_inputs():
                    label = self._label(*item)
                with phase('other_gpus'):
                    torch_dist.send_object_list([label], dst=grid.stage_to_global(self.stages - 1), device=_object_device())
            return self._micro_batches(items)
        if not self.engine.is_last_stage():
            return None
        labels = collections.deque()
        for _ in range(count):
            box = [None]
            with phase('other_gpus'):
                torch_dist.recv_object_list(box, src=grid.stage_to_global(0), device=_object_device())
            labels.append(box[0])
        # The last stage reads the labels only.
        return (((torch.zeros(1),), labels.popleft()) for _ in range(len(labels)))

    def _micro_batches(self, items):
        """One (features, label) after the other, when the engine asks: the features of a whole step hold the text of a
        prompt hundreds of times. What is used up is let go: the next rollout is made before this ends."""
        items = collections.deque(items)
        while items:
            item = items.popleft()
            with self._making_inputs():
                features = self._features(*item)
                # The last stage reads the labels it was sent.
                label = self._label(*item) if self.stages == 1 else (torch.zeros(1),)
            del item
            yield features, label
