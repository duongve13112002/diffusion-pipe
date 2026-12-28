"""One weight in the blocks of several pipeline stages.

Every stage is a process with a copy of the weight and the gradient of its own passes only. The copies start equal, get the sum
of their gradients before the norm and the step, are counted once in the norm, and so stay equal.
"""

import torch
import torch.distributed as dist


class StageTies:
    """The shared weights that lie on more than one stage of a pipeline: this rank's copies and the group each is shared with."""

    def __init__(self, module):
        grid = module._grid
        stages_of = {}
        for i, layer in enumerate(module._layer_specs):
            if isinstance(layer, torch.nn.Module):
                for p in layer.parameters():
                    stages_of.setdefault(id(p), (p, set()))[1].add(module.stage_owner(i))
        shared = [(p, tuple(sorted(stages))) for p, stages in stages_of.values() if len(stages) > 1]
        held = {id(p) for p in module.parameters()}
        self.weights, groups = [], {}
        # Every rank makes every group, in the same order.
        for stages in sorted({stages for _, stages in shared}):
            for data in range(grid.data_parallel_size):
                ranks = [grid.stage_to_global(stage_id=stage, data=data) for stage in stages]
                group = dist.new_group(ranks)
                if dist.get_rank() in ranks:
                    groups[stages] = group, ranks[0]
        for p, stages in shared:
            if id(p) in held:
                self.weights.append((p, *groups[stages]))
                if module.stage_id != stages[0]:
                    # Not in the norm of the gradient, nor in any other sum over the stages (utils/patches.py counts_in_norm).
                    p.ds_pipe_replicated = True

    @torch.no_grad()
    def broadcast(self, trained_only=False):
        """The copy of the first stage goes to the others: at the start, and after a step, where an optimizer that rounds at
        random (a bfloat16 weight's) moves two copies apart."""
        for p, group, first in self.weights:
            if p.requires_grad or not trained_only:
                dist.broadcast(p.data, first, group=group)

    def for_gradients(self):
        """[(weight, group)] whose gradients DeepSpeed's engine sums before it reduces and clips them. A copy whose passes gave it
        none joins with zeros: the other stages wait for it."""
        pairs = []
        for p, group, _ in self.weights:
            if p.requires_grad:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                pairs.append((p, group))
        return pairs
