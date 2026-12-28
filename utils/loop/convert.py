"""Turns a model into a looped one, in place: the list of blocks of each stack is replaced by one block an execution.

Every execution is a module of its own (the shell of a real block, so whatever finds blocks by their class or number works),
and the executions of a block hold the same Parameter objects for what they share. A shared Parameter gets the gradients of all
passes, the optimizer steps it once, and parameters() lists it once.

With a LoRA of its own (rank > 0) a pass keeps every small tensor (norms, biases, modulation tables) as well as every matrix
whose LoRA would not be much smaller than the matrix. The shared matrices start as the mean of the matrices the passes stand
for, and each LoRA as the best approximation of what its own differs from the mean by: at full rank the looped model is the original
(Relaxed Recursive Transformers, arXiv:2410.20672, Table G.2: mean with SVD 55.5, one block's matrices with SVD 50.5, mean with
LoRAs from zero 49.0). Without LoRAs the block is one of the original's, not a mean (the same table: 51.7 against 46.7).
"""

import copy
import math
import re

import torch
from torch import nn

from utils.loop.layers import AddsPass, LoopLinear, PassEmbedding, names_in_file
from utils.loop.plan import LoopPlan
from utils.loop.stacks import stacks_of

# A matrix whose LoRA would take more than this share of it is kept whole by every pass.
WORTH_SHARING = 0.5
TRAINABLE_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
FROZEN_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)     # under an adapter


def block_counts(pipeline, model_type):
    """{stack: how many blocks}; without a stack this one has none of (an Iris without pixel blocks)."""
    counts = {stack.name: len(stack.get(pipeline)) for stack in stacks_of(model_type)}
    return {name: count for name, count in counts.items() if count}


def linears_of(block, own=()):
    """{name: Linear} of a block: the modules whose matrix the passes can share."""
    return {name: m for name, m in block.named_modules()
            if isinstance(m, nn.Linear) and m.weight is not None and m.weight.ndim == 2 and f'{name}.weight' not in own}


def lora_is_worth(rank, shape):
    out, in_ = shape
    return rank * (out + in_) <= WORTH_SHARING * out * in_


def capped(rank, shape):
    return min(rank, *shape)


def _hidden_modules(block):
    """Modules a block refers to without holding them (Iris keeps its shared modulation in a tuple): a copy has to refer to the
    same ones."""
    inside = {id(m) for m in block.modules()}
    found = {}
    for module in block.modules():
        for value in module.__dict__.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(item, nn.Module) and id(item) not in inside:
                    found[id(item)] = item
    return found


def shell_of(block):
    """A copy of the block that holds the same Parameter objects."""
    memo = {id(p): p for p in block.parameters()}
    memo.update(_hidden_modules(block))
    return copy.deepcopy(block, memo)


def set_parameter(module, name, value):
    *parents, last = name.split('.')
    for part in parents:
        module = getattr(module, part)
    module._parameters[last] = value


def _new(tensor, dtype=None, device=None, requires_grad=True):
    return nn.Parameter(tensor.detach().to(device=device or tensor.device, dtype=dtype or tensor.dtype, copy=True),
                        requires_grad=requires_grad)


def low_rank(matrix, rank, seed=0):
    """(up, down) with up @ down the best approximation of that rank, the singular values divided evenly between the two (as
    the released Looped Ideogram's are). In float32 on the matrix' device, the same on every rank of a run."""
    out, in_ = matrix.shape
    if rank >= min(out, in_) or rank * 4 >= min(out, in_):
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    else:
        # Subspace iteration (Halko, Martinsson and Tropp 2011), with twice the passes of utils/oplora.py: the values count here.
        generator = torch.Generator(matrix.device).manual_seed(seed)
        width = min(rank + max(8, rank // 8), out, in_)
        q, _ = torch.linalg.qr(matrix @ torch.randn(in_, width, generator=generator, device=matrix.device, dtype=matrix.dtype))
        for _ in range(4):
            z, _ = torch.linalg.qr(matrix.T @ q)
            q, _ = torch.linalg.qr(matrix @ z)
        small, s, vh = torch.linalg.svd(q.T @ matrix, full_matrices=False)
        u = q @ small
    root = s[:rank].clamp(min=0).sqrt()
    return u[:, :rank] * root, root[:, None] * vh[:rank]


def _start_of_lora(delta, rank, seed, size=0.0):
    """The factors a LoRA starts with. Where nothing is to be corrected (every pass stands for the same block, whose mean differs from it
    by rounding: `size` is the norm of the matrix) they start as a LoRA does: up zero, down random, as two zero factors would get no
    gradient."""
    up, down = low_rank(delta, rank, seed)
    if not up.any() or delta.norm() <= 4 * torch.finfo(torch.float32).eps * size:
        up = torch.zeros_like(up)
        generator = torch.Generator(down.device).manual_seed(seed)
        bound = 1 / math.sqrt(down.shape[1])
        down = torch.rand(down.shape, generator=generator, device=down.device, dtype=down.dtype) * 2 * bound - bound
    return up, down


def _check_alike(stack, blocks, executions):
    """Blocks that take each other's place have to be built alike."""
    def shape_of(i):
        return type(blocks[i]).__name__, {n: tuple(p.shape) for n, p in blocks[i].named_parameters()}
    if stack.fixed_last and (executions[-1].block != len(blocks) - 1 or executions[-1].segment is not None):
        raise ValueError(f'[loop] stack {stack.name!r}: the last block ({len(blocks) - 1}) is built differently and has to stay the last one, '
                         'kept and outside of every segment.')
    for e in executions:
        if e.shared and e.source != e.block and shape_of(e.source) != shape_of(e.block):
            raise ValueError(f'[loop] stack {stack.name!r}: block {e.block} cannot stand for block {e.source}, which is built differently. '
                             'Keep that block outside of the segment.')


def _check_trainable(stack, executions, blocks, trained):
    allowed = TRAINABLE_DTYPES if trained else TRAINABLE_DTYPES + FROZEN_DTYPES
    for i in sorted({e.block for e in executions if e.shared} | {e.source for e in executions if e.shared}):
        for name, p in blocks[i].named_parameters():
            if type(p) is not nn.Parameter or p.dtype not in allowed:
                raise ValueError(f'[loop] needs plain weights in the looped blocks, and {stack.name}.{i}.{name} is '
                                 f'{type(p).__name__} in {p.dtype}. Load the model in bfloat16 (transformer_dtype or diffusion_model_dtype) or '
                                 'from a checkpoint that is not quantized.')


@torch.no_grad()
def convert_stack(stack, blocks, executions, pass_embedding, start=True, device=None, made=None, trained=True):
    """The blocks of the executions. `start` false leaves the shared matrices and LoRAs at zero, for a file to fill. `made`: a dict
    that keeps the LoRAs for the next conversion of the same blocks, which cuts them to its own (smaller) rank. `trained`: False for blocks
    that stay frozen, whose matrices can be in float8."""
    _check_alike(stack, blocks, executions)
    _check_trainable(stack, executions, blocks, trained)
    passes = {}
    for i, e in enumerate(executions):
        if e.shared:
            passes.setdefault(e.block, []).append(i)
    # block -> name -> the Parameter its passes share
    shared, factors = {}, {}
    for block, indices in passes.items():
        original = blocks[block]
        run = [executions[i] for i in indices]
        all_corrected = all(e.rank for e in run)
        common = {name: p for name, p in original.named_parameters() if name not in stack.own}
        for name, linear in linears_of(original, stack.own).items():
            key = f'{name}.weight'
            weight = linear.weight
            corrected = [i for i in indices if executions[i].rank
                         and lora_is_worth(capped(executions[i].rank, weight.shape), weight.shape)]
            if not corrected:
                continue
            work = device or weight.device

            def of(source):
                return blocks[source].get_submodule(name).weight.detach().to(work, torch.float32)
            base = weight.detach().to(work, torch.float32)
            if start and all_corrected and len(corrected) == len(indices):
                mean = torch.zeros_like(base)
                for i in indices:
                    mean += of(executions[i].source)
                stored = _new(mean / len(indices), weight.dtype, weight.device)
                base = stored.detach().to(work, torch.float32)  # as rounded: the LoRAs correct that too
                common[key] = stored
            for i in corrected:
                rank = capped(executions[i].rank, weight.shape)
                if start:
                    # What the LoRA makes up for: the matrix of the pass' block less the shared one.
                    of_what = (stack.name, name, i, executions[i].source, block, common[key] is weight, tuple(executions[j].source for j in indices))
                    up, down = made.get(of_what, (None, None)) if made is not None else (None, None)
                    if up is None or up.shape[1] < rank:
                        up, down = _start_of_lora(of(executions[i].source) - base, rank, seed=i, size=base.norm())
                        if made is not None:
                            made[of_what] = up, down
                    up, down = up[:, :rank], down[:rank]
                else:
                    up, down = base.new_zeros(weight.shape[0], rank), base.new_zeros(rank, weight.shape[1])
                # Added to the matrix by every pass: float8 would round them too coarsely for the little memory it saves.
                dtype = weight.dtype if weight.dtype not in FROZEN_DTYPES else torch.bfloat16
                factors[i, name] = _new(down, dtype, weight.device), _new(up, dtype, weight.device)
        shared[block] = common

    out = []
    for i, e in enumerate(executions):
        if not e.shared:
            shell = blocks[e.block]
        else:
            # What a pass with a LoRA keeps for itself is that of the block it stands for.
            origin = blocks[e.source if e.rank else e.block]
            shell = shell_of(origin)
            for name, p in origin.named_parameters():
                linear = name.removesuffix('.weight')
                if (i, linear) in factors or (not e.rank and name not in stack.own):
                    set_parameter(shell, name, shared[e.block][name])
                else:
                    set_parameter(shell, name, _new(p))
            for name in [n for (j, n) in factors if j == i]:
                parent, _, last = name.rpartition('.')
                parent = shell.get_submodule(parent)
                wrapped = LoopLinear(shell.get_submodule(name), *factors[i, name])
                if isinstance(parent, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
                    parent[int(last) if not isinstance(parent, nn.ModuleDict) else last] = wrapped
                else:
                    setattr(parent, last, wrapped)
            if pass_embedding and not e.rank and stack.condition:
                p = next(shell.parameters())
                dtype = torch.bfloat16 if p.dtype in FROZEN_DTYPES else None if p.dtype == torch.float64 else p.dtype
                shell.loop_embedding = PassEmbedding(stack.width(blocks[e.block]), dtype, p.device)
                if stack.hook:
                    shell.register_forward_pre_hook(AddsPass(stack.condition), with_kwargs=True)
            shell.train(origin.training)
        shell.loop_execution = e
        out.append(shell)
    return out


def convert(pipeline, plan, start=True, device=None, made=None, trained=True):
    """Replaces the blocks of the pipeline's model by the executions of the plan. The original blocks are not written to: whoever
    holds them (a teacher, the measuring tool) keeps the original model."""
    stacks = {s.name: s for s in stacks_of(plan.model_type)}
    originals = {name: stacks[name].get(pipeline) for name in plan.stacks}
    for name, blocks in originals.items():
        if len(blocks) != plan.counts[name]:
            raise ValueError(f'[loop]: the plan is of a model with {plan.counts[name]} blocks in {name!r}, and this one has {len(blocks)}')
    if device is None and torch.cuda.is_available():
        device = torch.device('cuda', torch.cuda.current_device())
    # The number of a block in the original's numbering of all its blocks, for the layers that go by it.
    before = {name: plan.counts.get(stacks[name].offset, 0) if stacks[name].offset else 0 for name in plan.stacks}
    converted = {}
    for name, executions in plan.stacks.items():
        converted[name] = convert_stack(stacks[name], originals[name], executions, plan.pass_embedding, start, device, made, trained)
        for shell, e in zip(converted[name], executions):
            shell.loop_position = e.position + before[name]
            shell.loop_until = None if e.until is None else e.until + before[name]
    for name, blocks in converted.items():
        stacks[name].put(pipeline, blocks)
    name_parameters(pipeline, plan)
    pipeline.loop_plan = plan
    if hasattr(pipeline, 'blocks_replaced'):
        pipeline.blocks_replaced()
    return originals


def roots_of(pipeline, model_type):
    """The networks the stacks of a model lie in."""
    roots = {}
    for stack in stacks_of(model_type):
        module = getattr(pipeline, stack.root)
        roots[id(module)] = module
    return list(roots.values())


def name_parameters(pipeline, plan):
    """original_name of every parameter of the executions: its name in the looped model, a shared one that of the first pass.
    The saver, the EMA and the parameter groups go by it, and a copied Parameter has lost it."""
    for root in roots_of(pipeline, plan.model_type):
        inside = {id(p) for stack in stacks_of(plan.model_type) if getattr(pipeline, stack.root) is root
                  for block in stack.get(pipeline) for p in block.parameters()}
        rename = names_in_file(root) or str
        for name, p in root.named_parameters():
            if id(p) in inside or not hasattr(p, 'original_name'):
                p.original_name = rename(name)
    # What the looped model's file holds. A run may add layers of its own later ([turbo]'s output layer), which go into other files.
    pipeline.loop_tensors = frozenset(name for root in roots_of(pipeline, plan.model_type)
                                      for name in (*(p.original_name for p in root.parameters()), *root.state_dict()))
    number_by_original(pipeline, plan)


def number_by_original(pipeline, plan):
    """loop_name of the parameters of the looped blocks: original_name with the number the block has in the original, for settings that
    go by block (MOSS-Image's block_lr_scale). Again after an adapter is put on, which brings parameters of its own."""
    for _, _, block in looped_blocks(pipeline, plan.model_type):
        for p in block.parameters():
            # A shared one is named by its first pass.
            if not hasattr(p, 'loop_name') and hasattr(p, 'original_name'):
                p.loop_name = re.sub(r'\.\d+\.', f'.{block.loop_execution.position}.', p.original_name, count=1)


def adapter_for_passes(pipeline, network, wanted, tensors):
    """An adapter of the original model for the looped one: every pass takes the tensors of the block whose place it has. `network`: the
    one the adapter is on, `wanted`: the names of its adapter's weights, `tensors`: {name: tensor} of the original's."""
    plan = pipeline.loop_plan
    paths = {id(m): name for name, m in network.named_modules()}
    of_block, blocks, before = {}, set(), {}
    for stack in stacks_of(plan.model_type):
        if stack.name in plan.stacks:
            passes = stack.get(pipeline)
            parent, _, last = paths[id(passes[0])].rpartition('.')
            word, at = last.rstrip('0123456789'), before.get(parent, 0)     # Cosmos: block0; Iris: two stacks in one list
            before[parent] = at + plan.counts[stack.name]
            blocks.update(f'{parent}.{word}{at + i}' for i in range(plan.counts[stack.name]))
            of_block.update({paths[id(block)]: f'{parent}.{word}{at + block.loop_execution.position}' for block in passes})
    out, used = {}, set()
    for name in wanted:
        path = next((name[:i] for i, c in enumerate(name) if c == '.' and name[:i] in of_block), None)
        source = name if path is None else of_block[path] + name[len(path):]
        if source in tensors:
            out[name] = tensors[source]
            used.add(source)
    # The part of a block that no pass stands for goes with the block.
    gone = tuple(f'{block}.' for block in blocks - set(of_block.values()))
    if strange := sorted(name for name in set(tensors) - used if not name.startswith(gone)):
        raise RuntimeError(f'the adapter has {len(strange)} weights that nothing in the looped model takes ({", ".join(strange[:3])}...)')
    return out


def restore(pipeline, model_type, originals):
    """Puts the blocks convert returned back."""
    pipeline.loop_plan = pipeline.loop_tensors = None
    for stack in stacks_of(model_type):
        if stack.name in originals:
            stack.put(pipeline, originals[stack.name])
            for block in originals[stack.name]:
                for name in ('loop_execution', 'loop_position', 'loop_until'):
                    block.__dict__.pop(name, None)


def looped_blocks(pipeline, model_type):
    """[(stack, execution's index, block)] of a converted model."""
    return [(stack, i, block) for stack in stacks_of(model_type) for i, block in enumerate(stack.get(pipeline))
            if hasattr(block, 'loop_execution')]


def make_plan(pipeline, settings):
    """The LoopPlan of a [loop] table for this model."""
    from utils.loop.plan import stack_executions
    counts = block_counts(pipeline, settings.model_type)
    if none := sorted(({s.stack for s in settings.segments} | set(settings.keep)) - set(counts)):
        raise ValueError(f'[loop] names the blocks {none}, and this model has none of that kind, only {list(counts)}')
    stacks = {}
    for name, count in counts.items():
        segments = [(i, s) for i, s in enumerate(settings.segments) if s.stack == name]
        stacks[name] = stack_executions(count, settings.keep.get(name), segments, name if len(counts) > 1 else '')
    return LoopPlan(settings.model_type, counts, stacks, settings.pass_embedding)
