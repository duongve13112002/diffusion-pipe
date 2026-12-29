"""Resolution of the `optimizer.type` name to a class, shared by train.py and the tools.

Kept free of training-stack imports (no deepspeed, no models) so it can be unit-tested on CPU,
the same reason utils/lr_schedule.py is.

Only the *name to class* mapping lives here. Everything train.py does around it -- parameter
groups from the model, the weight-decay split keyed on `p.original_name`, gradient release with
its pipeline-engine monkeypatching, the GenericOptim 2-d/other split -- stays in train.py,
because all of it depends on the pipeline model. What is shared is the answer to "what does
`type = 'adamw8bit'` mean", and that answer should not be written down twice.

Optimizer imports are deliberately lazy: bitsandbytes, optimi, torchao and pytorch_optimizer are
optional, and a user of plain AdamW should not need any of them installed.
"""

import itertools
import random
import types

from utils.isolate_rng import same_random_numbers


def resolve_optimizer_class(optim_config):
    """Return (klass, args, kwargs) for an [optimizer] config table.

    `type` selects the class; every other key is passed through to its constructor, except the
    ones train.py consumes itself (`type`, `gradient_release`). `args` is non-empty only for
    wrapper optimizers that take an inner class positionally.
    """
    optim_type = optim_config['type']
    optim_type_lower = optim_type.lower()

    args = []
    kwargs = {k: v for k, v in optim_config.items() if k not in ('type', 'gradient_release')}

    if optim_type_lower == 'adamw':
        import torch
        # TODO: fix this. Building DeepSpeed's fused Adam extension fails with
        # "fatal error: cuda_runtime.h: No such file or directory".
        # klass = deepspeed.ops.adam.FusedAdam
        klass = torch.optim.AdamW
    elif optim_type_lower == 'adamw8bit':
        from optimizers import adamw_8bit
        klass = adamw_8bit.AdamW8bit
    elif optim_type_lower == 'adamw_optimi':
        import optimi
        klass = optimi.AdamW
    elif optim_type_lower == 'stableadamw':
        import optimi
        klass = optimi.StableAdamW
    elif optim_type_lower == 'sgd':
        import torch
        klass = torch.optim.SGD
    elif optim_type_lower == 'adamw8bitkahan':
        from optimizers import adamw_8bit
        klass = adamw_8bit.AdamW8bitKahan
    elif optim_type_lower == 'offload':
        import torch
        from torchao.prototype.low_bit_optim import CPUOffloadOptimizer
        klass = CPUOffloadOptimizer
        args.append(torch.optim.AdamW)
        kwargs['fused'] = True
    elif optim_type_lower == 'automagic':
        from optimizers import automagic
        klass = automagic.Automagic
    elif optim_type_lower == 'genericoptim':
        from optimizers import generic_optim
        klass = generic_optim.GenericOptim
    else:
        import pytorch_optimizer
        klass = getattr(pytorch_optimizer, optim_type, None)
        if klass is None:
            # The names are spelled as the package does (Lion); a lower case spelling finds it too.
            by_lower = {name.lower(): name for name in dir(pytorch_optimizer)}
            if optim_type_lower not in by_lower:
                raise AttributeError(f"module 'pytorch_optimizer' has no optimizer '{optim_type}'")
            klass = getattr(pytorch_optimizer, by_lower[optim_type_lower])

    return klass, args, kwargs


def step_alike(optimizer, global_step):
    """For data-parallel copies of the weights: each is stepped from the same gradient and nothing compares them again, so an
    optimizer that draws random numbers (Kron, Magma, GenericOptim's projections, stochastic rounding) must draw the same on
    all of them, or they drift apart. `global_step()`: the number of the step, alike on every rank and after a resume."""
    step, calls = optimizer.step, itertools.count()

    def stepped(self, *args, **kwargs):
        seed = random.Random(f'{global_step()}/{next(calls)}').getrandbits(32)
        with same_random_numbers(seed):
            return step(*args, **kwargs)
    # A method, as the learning rate schedulers of PyTorch bind what they find here again.
    optimizer.step = types.MethodType(stepped, optimizer)
    return optimizer
