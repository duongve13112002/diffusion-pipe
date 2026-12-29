"""Not a test: test_every_model_on_stages.py starts four of it, as two machines with two GPUs. Each model of
tools/training_speed_models.py trains a step and evaluates with its own prepare_inputs, loss and data loader:
- through the pipeline engine of train.py, cut into 4 stages at every kind of place its layers have, and into 2 with 2 copies,
- with ZeRO-2 and ZeRO-3,
- with [teacher] and with [loop], on 4 and 2 stages,
- and makes a forward outside a step, as the images of [rl], [turbo] and [preview] are made.
Which modules run must not depend on the data.
Losses, gradients and outputs must be those of one process.

    RANK=.. WORLD_SIZE=4 LOCAL_RANK=.. python stages_of_every_model.py [--some] <model> [<model> ...]

--some: one case of each kind."""

import contextlib
import copy
import functools
import gc
import io
import os
import random
import socket
import sys
import traceback
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('DS_ACCELERATOR', 'cpu')
warnings.filterwarnings('ignore')

import test.conftest  # noqa: E402, F401
import torch  # noqa: E402

from tools import training_speed_models as M  # noqa: E402

M.as_in_training('cpu')

import deepspeed  # noqa: E402
import deepspeed.ops  # noqa: E402

from tools.check_training_speed import checkpoint_kinds  # noqa: E402
from utils import model_teacher  # noqa: E402
from utils.dataset import PipelineDataLoader, split_batch  # noqa: E402
from utils.loop import convert  # noqa: E402
from utils.loop.plan import LoopPlan, Segment, stack_executions  # noqa: E402
from utils.loop.run import LoopRun  # noqa: E402
from utils.loop.stacks import stacks_of  # noqa: E402
from utils.pipeline import ManualPipelineModule  # noqa: E402
from utils.pipeline_optim import DummyOptimizer  # noqa: E402
from utils.preview import StageForwards  # noqa: E402
from utils.zero_engine import DEFAULTS, create_engine, gathered  # noqa: E402

RANK = int(os.environ['RANK'])
socket.gethostname = lambda: f'node{RANK // 2}'
MICRO_BATCHES = 2


class Kept(torch.optim.SGD):
    """Keeps the gradients a step is taken with, and leaves the weights as they are."""

    def step(self, closure=None):
        self.gradients = {id(p): p.grad.detach().clone() for group in self.param_groups for p in group['params'] if p.grad is not None}


class Becomes(torch.optim.SGD):
    """Each weight becomes the gradient the step is taken with: ZeRO has the gradients in pieces."""

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                p.copy_(p.grad) if p.grad is not None else p.zero_()


class Batches(torch.utils.data.Dataset):
    """The rows of one data-parallel rank."""
    dataset_config = {}

    def __init__(self, inputs):
        self.inputs = inputs

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return copy.deepcopy(self.inputs)

    def set_epoch(self, epoch):
        pass

    def is_batch_fill_static(self):
        return True


def conversations(rows, replica):
    """Rows of a [[directory]] with conversations, whose global batch gives pictures to some of the data-parallel ranks alone."""
    if replica % 2:
        rows = [{'text': 'a story about a cat ' * (i + 1)} for i in range(rows)]
    else:
        picture = (torch.rand(3, 64, 96, generator=torch.Generator().manual_seed(replica)) * 255).to(torch.uint8)
        rows = [{'fragments': [('image', None, False), ('text', 'what is it', False), ('text', 'a cat ' * (i + 1), True)],
                 'images': [picture], 'sizes': [(64, 96)]} for i in range(rows)]
    return {'conversation': rows, 'caption': [''] * len(rows), 'mask': None}


def with_other_rows(key, value):
    """Other contents and shorter captions, of the shapes a batch of the same bucket has."""
    if isinstance(value, list) and value and all(map(torch.is_tensor, value)):
        return [with_other_rows(key, value[-1]) for _ in value]
    if not torch.is_tensor(value):
        return value
    if 'mask' in key and value.ndim == 2:
        value = value.clone()
        value[:, value.shape[1] // 2:] = 0
        return value
    if value.is_floating_point():
        return torch.randn(value.shape, generator=torch.Generator().manual_seed(7)).to(value.dtype)
    return value


def rows_of(inputs, replica, talks=False):
    """The batch of a data-parallel copy: every second one has other rows, with shorter captions."""
    if talks:
        return conversations(len(inputs['caption']), replica)
    return {key: with_other_rows(key, value) for key, value in inputs.items()} if replica % 2 else inputs


def build(name, talks=False, zero=None):
    """(the tiny net, one batch as the dataset gives it), the same on every rank. talks: with the loss of a text. zero: the stage
    of [zero]."""
    torch.manual_seed(0)
    made = []
    make, size, _ = M.MODELS[name]

    def noted(*args):
        made.append(make(*args))
        if talks:
            made[0][0].has_text_loss = True
        if zero:
            made[0][0].config = {**made[0][0].config, 'zero': {'stage': zero}}
        return made[0]
    M.MODELS[name] = (noted, size, None)
    try:
        net = M.build_net(name)
    finally:
        M.MODELS[name] = (make, size, None)
    pipe, model, inputs, _ = made[0]
    prepare = pipe.prepare_inputs
    in_bf16 = next(model.parameters()).dtype == M.BF16

    def prepare_inputs(inputs, timestep_quantile=None):
        # Every rank draws noise of its own.
        torch.manual_seed(net.seed)
        random.seed(net.seed)
        features, label = prepare(inputs, timestep_quantile=timestep_quantile)
        if in_bf16:   # what the autocast of the GPU does
            features = tuple(t.to(M.BF16) if t is not None and t.is_floating_point() else t for t in features)
        return features, label
    pipe.prepare_inputs = prepare_inputs
    return net, inputs


def trained(net, how):
    """What is trained: everything, or as with an adapter the linear layers of the blocks alone."""
    blocks = [block for built, _ in net.blocks for block in built] or net.modules()
    linear = {id(m.weight) for block in blocks for m in block.modules()
              if getattr(m, 'weight', None) is not None and m.weight.ndim == 2 and not isinstance(m, torch.nn.Embedding)}
    for p in net.parameters().values():
        p.requires_grad_(how == 'full' or id(p) in linear)


def teacher_of(name):
    """[teacher] with other weights than the student's, and the net its layers are of."""
    net, _ = build(name)
    with torch.no_grad():
        for p in net.parameters().values():
            p.mul_(1.1).requires_grad_(False)
    teacher = model_teacher.ModelTeacher(model_teacher.ModelTeacherConfig(0.5, 'none', 0, None), layers=net.layers,
                                         select=net.pipe.teacher_targets_of, device=torch.device('cpu'))
    return teacher


def loss_with(teacher, pipe):
    return model_teacher.wrap_loss_fn(pipe.get_loss_fn(), teacher, pipe.data_loss_weight, pipe.get_teacher_loss_fn(), pipe.teacher_label_targets)


def one_process(name, copies, how, taught=False, talks=False):
    """(loss of a step, gradients by name, loss of an evaluation) of the mean over the data-parallel copies"""
    net, inputs = build(name, talks)
    trained(net, how)
    teacher = teacher_of(name) if taught else None
    loss_fn = loss_with(teacher, net.pipe) if taught else net.pipe.get_loss_fn()
    engine = types.SimpleNamespace(is_pipe_parallel=False)

    def losses(quantile=None):
        total = 0
        for replica in range(copies):
            net.seed = 100 + replica
            loader = PipelineDataLoader(Batches(rows_of(inputs, replica, talks)), engine, MICRO_BATCHES, net.pipe, num_dataloader_workers=0,
                                        teacher=teacher if quantile is None else None)
            loader.set_eval_quantile(quantile)
            for _ in range(MICRO_BATCHES):
                x, label = next(loader)
                for layer in net.layers:
                    x = layer(x)
                total = total + loss_fn(x, label) / MICRO_BATCHES / copies
        return total
    loss = losses()
    loss.backward()
    with torch.no_grad():
        evaluated = losses(0.5)
    return loss.item(), {n: p.grad for n, p in net.parameters().items() if p.grad is not None}, evaluated.item()


class Forwards(StageForwards):
    """What the images of [rl], [turbo] and [preview] are made with: a forward outside a step, asked for by the first stage."""

    def __init__(self, engine, net):
        self.model = net.pipe
        self._attach(engine, engine.module)

    def _branch(self):
        return contextlib.nullcontext()


def forward_is_off(name, engine, net, inputs):
    """By how much a forward over the stages is not that of the layers alone, on the first stage."""
    forwards = Forwards(engine, net)
    with torch.no_grad():
        if not forwards.first:
            forwards._follow()
            return 0.0
        features = split_batch(net.pipe.prepare_inputs(inputs, timestep_quantile=0.5), 1)[0][0]
        found = forwards._run(features)
        forwards._command(None)
        x = tuple(t.clone() for t in features)
        for layer in build(name)[0].layers:
            x = layer(x)
        alone = forwards._prediction(x)
    return ((found - alone).norm() / alone.norm()).item()


def on_stages(name, stages, split, how, checkpointing, taught=False, looped=False, copies=None):
    """The same of this rank's stage, and the names of its parameters. `looped`: every stack runs its first block twice, next to
    the original as its teacher. `copies`: how many of the data-parallel copies draw noise of their own (none: all)."""
    net, inputs = build(name)
    trained(net, how)
    teacher = teacher_of(name) if taught or looped else None
    loss_fn = net.pipe.get_loss_fn() if teacher is None else loss_with(teacher, net.pipe)
    layers, loop, teacher_split = net.layers, None, None
    if looped:
        loop, split, teacher_split = loop_of(name, net.pipe, stages, teacher)
        layers = loop.add_taps(net.pipe.to_layers())
        loss_fn = loss_with(teacher, net.pipe)
    with contextlib.redirect_stdout(io.StringIO()):
        module = ManualPipelineModule(
            layers=layers, num_stages=stages, partition_method='manual' if split else 'parameters', manual_partition_split=split,
            loss_fn=loss_fn, dynamic_shape=True, activation_checkpoint_interval=1 if checkpointing else 0,
            activation_checkpoint_func=checkpoint_kinds()[checkpointing or 'true'], checkpointable_layers=net.pipe.checkpointable_layers,
            mark_first_stage_inputs=checkpointing in ('reentrant', 'unsloth'))
    net.pipe.pipeline_model = module
    parameters = [p for p in module.parameters() if p.requires_grad]
    if looped:
        loop.tie_stages(module)
        parameters = loop.stepped_here(parameters)
    optimizer = Kept(parameters, lr=1.0) if parameters else DummyOptimizer()
    ds_config = {'train_micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': MICRO_BATCHES, 'gradient_clipping': 0.0,
                 'steps_per_print': 10**9, 'zero_allow_untested_optimizer': True}
    engine, *_ = deepspeed.initialize(model=module, model_parameters=parameters, optimizer=optimizer, config=dict(ds_config))
    engine._support_torch_style_backward = True
    grid = engine.grid
    # What a stage draws itself is not what the first one has drawn.
    copy = grid.get_data_parallel_rank()
    replica = copy % copies if copies else copy
    net.seed = 100 + replica if engine.is_first_stage() else 9000 + RANK
    inputs = rows_of(inputs, replica)
    teachers = None
    if looped:
        loop.after_optimizer()
        loop.listen(teacher.layers, module)
        loop.attach(MICRO_BATCHES, None, lambda: (teacher.step, teacher.config))
        loop.before_step()
    if teacher is not None and stages > 1:
        method = ('manual', teacher_split) if looped else model_teacher.teacher_partition(teacher.layers, stages, 'parameters', None)
        with contextlib.redirect_stdout(io.StringIO()):
            of_teacher = ManualPipelineModule(layers=teacher.layers, num_stages=stages, partition_method=method[0],
                                              manual_partition_split=method[1], loss_fn=None, dynamic_shape=True)
        teacher_engine, *_ = deepspeed.initialize(model=of_teacher, config=dict(ds_config))
        teacher_engine._support_torch_style_backward = True
        teachers = model_teacher.TeacherPipeline(teacher, teacher_engine, protect=module,
                                                 hooks=model_teacher.label_hooks_for(net.pipe, own_teacher=False))

    def micro_batches(loader):
        if not (engine.is_first_stage() or engine.is_last_stage()):
            return None
        return [next(loader) for _ in range(MICRO_BATCHES)]
    loader = PipelineDataLoader(Batches(inputs), engine, MICRO_BATCHES, net.pipe, num_dataloader_workers=0,
                                teacher=teacher if stages == 1 else None)
    engine.reset_activation_shape()
    items = micro_batches(loader)
    if teachers is not None:
        items = teachers.attach(items)
    loss = engine.train_batch(iter(items or ())).item()
    kept = getattr(optimizer, 'gradients', {})
    if looped:
        of_loop = {p.original_name: p for root in convert.roots_of(net.pipe, loop.plan.model_type) for p in root.parameters()}
        stepped = {id(p) for p in parameters}
        return (loss, {n: kept[id(p)] for n, p in of_loop.items() if id(p) in kept}, None, {n for n, p in of_loop.items() if id(p) in stepped},
                len(loop.ties.copies) if loop.ties is not None else 0)
    loader = PipelineDataLoader(Batches(inputs), engine, MICRO_BATCHES, net.pipe, num_dataloader_workers=0)
    loader.set_eval_quantile(0.5)
    engine.reset_activation_shape()
    evaluated = engine.eval_batch(iter(micro_batches(loader) or ()), num_micro_batches=MICRO_BATCHES).item()
    off = forward_is_off(name, engine, net, inputs)
    if not off <= 1e-4:
        raise RuntimeError(f'a forward over the stages is off by {off:.1e}')
    mine = {id(p) for p in module.parameters()}
    parameters = {n: p for n, p in net.parameters().items() if id(p) in mine}
    return loss, {n: kept[id(p)] for n, p in parameters.items() if id(p) in kept}, evaluated, set(parameters)


def kind_of(name):
    """[model] type"""
    return 'flux2' if name.startswith('flux2') else name.split()[0]


def loop_of(name, pipe, stages, teacher):
    """(the run of [loop], the student's split, the teacher's) with every stack of blocks shared between two passes."""
    kind = kind_of(name)
    loop = LoopRun({'model': {'type': kind, 'dtype': 'float32'}, 'teacher': {}, 'pipeline_stages': stages,
                    'loop': {'segments': [{'blocks': 0, 'times': 2, 'stack': stacks_of(kind)[0].name}], 'feature_weight': 0.7}})
    counts = convert.block_counts(pipe, kind)
    loop.plan = LoopPlan(kind, counts, {stack: stack_executions(n, None, [(0, Segment(0, 0, 2, 0))]) for stack, n in counts.items()}, True)
    loop.block_classes = {s.name: type(s.get(pipe)[0]).__name__ for s in stacks_of(kind) if s.name in loop.plan.stacks}
    loop.features.count = sum(e.ends_group for executions in loop.plan.stacks.values() for e in executions)
    split, teacher_split = loop.splits(teacher.layers) if stages > 1 else (None, None)
    convert.convert(pipe, loop.plan)
    return loop, split, teacher_split


def with_zero(name, stage, how, checkpointing, talks=False):
    net, inputs = build(name, talks, stage)
    inputs = rows_of(inputs, RANK, talks)
    trained(net, how)
    module = ManualPipelineModule(
        layers=net.layers, num_stages=1, partition_method='uniform', loss_fn=net.pipe.get_loss_fn(), dynamic_shape=True,
        activation_checkpoint_interval=1 if checkpointing else 0, activation_checkpoint_func=checkpoint_kinds()[checkpointing or 'true'],
        checkpointable_layers=net.pipe.checkpointable_layers, mark_first_stage_inputs=checkpointing in ('reentrant', 'unsloth'))
    net.pipe.pipeline_model = module
    parameters = net.parameters()
    table = {**DEFAULTS, 'stage': stage}
    engine = create_engine(None, module, {
        'train_micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': MICRO_BATCHES, 'gradient_clipping': 0.0, 'steps_per_print': 10**9,
        'zero_allow_untested_optimizer': True, 'zero_optimization': {'stage': stage}}, lambda params: Becomes(params, lr=1.0),
        [p for p in parameters.values() if p.requires_grad], table)
    net.seed = 100 + RANK
    evaluated, loss = None, None
    for quantile in (0.5, None):
        loader = PipelineDataLoader(Batches(inputs), engine, MICRO_BATCHES, net.pipe, num_dataloader_workers=0)
        loader.set_eval_quantile(quantile)
        micro_batches = iter([next(loader) for _ in range(MICRO_BATCHES)])
        if quantile is None:
            loss = engine.train_batch(micro_batches).item()
        else:
            evaluated = engine.eval_batch(micro_batches, num_micro_batches=MICRO_BATCHES).item()
    gradients = {}
    for n, p in parameters.items():
        if p.requires_grad:
            with gathered([p]):
                gradients[n] = p.detach().clone()
    return loss, gradients, evaluated, set(parameters)


def compare(name, reference, found, tolerance):
    loss, gradients, evaluated = reference
    here, mine, evaluated_here, parameters = found[:4]
    wrong = []
    for what, a, b in (('loss', here, loss), ('evaluation', evaluated_here, evaluated)):
        if a is not None and not abs(a - b) <= tolerance * abs(b):
            wrong.append(f'{what} {a} instead of {b}')
    whole = torch.stack([g.float().norm() for g in gradients.values()]).norm()
    for n in sorted(parameters):
        a, b = mine.get(n), gradients.get(n)
        if a is None and b is None:
            continue
        a, b = torch.zeros_like(b) if a is None else a, torch.zeros_like(a) if b is None else b
        off = ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-4 * whole)).item()
        if not off <= 10 * tolerance:
            wrong.append(f'gradient of {n} off by {off:.1e}')
    return wrong


def order_of_modules(name):
    """What of the order the modules with weights run in depends on the data. With [zero] stage = 3 each call collects weights from
    every rank, and every rank has rows of its own: a module that runs on one of them alone leaves it waiting for the others."""
    net, inputs = build(name, zero=3)
    layers = [layer for layer in net.layers if isinstance(layer, torch.nn.Module)]
    called = []
    for i, layer in enumerate(layers):
        for n, module in layer.named_modules():
            # HiDream's text encoder: utils/kept_text.py has the ranks agree on whether it runs.
            if next(module.parameters(recurse=False), None) is not None and 'llama_model' not in n:
                module.register_forward_pre_hook(lambda module, args, n=f'{i}.{n}': called.append(n))
    wrong = []
    for training in (True, False):
        orders = []
        for layer in layers:
            layer.train(training)
        for rows in (inputs, rows_of(inputs, 1)):
            for net.seed, quantile in ((100, None), (101, 0.02), (102, 0.98)):
                called.clear()
                x = split_batch(net.pipe.prepare_inputs(copy.deepcopy(rows), timestep_quantile=quantile), 1)[0][0]
                with torch.set_grad_enabled(training):
                    for layer in net.layers:
                        x = layer(x)
                orders.append(list(called))
        for order in orders[1:]:
            if order != orders[0]:
                differ = [n for n in dict.fromkeys(orders[0] + order) if orders[0].count(n) != order.count(n)]
                wrong.append(f'{"training" if training else "evaluation"}: other rows run other modules: {differ[:4] or "in another order"}')
                break
    return wrong


def cuts(net, stages):
    """Splits into this many stages that together cut between every two kinds of layers that follow each other."""
    kinds = {}
    for i in range(1, len(net.layers)):
        kinds.setdefault((type(net.layers[i - 1]).__name__, type(net.layers[i]).__name__), i)
    left, everywhere = sorted(kinds.values()), list(range(1, len(net.layers)))
    found = []
    while left:
        # As far apart as they are, filled up with other places.
        split, left = left[:stages - 1], left[stages - 1:]
        split += [i for i in everywhere if i not in split][:stages - 1 - len(split)]
        found.append(sorted(split))
    return found


def end_groups():
    """The process groups of a case's engines: gloo's threads of each would go on for the rest of the run."""
    torch.distributed.barrier()
    deepspeed.utils.groups._release_process_group_references()
    world = torch.distributed.distributed_c10d._world
    for group in list(world.pg_map):
        if group is not world.default_pg:
            torch.distributed.destroy_process_group(group)


def run(name, some=False):
    net, _ = build(name)
    in_bf16 = any(p.dtype == M.BF16 for p in net.parameters().values())
    tolerance = 3e-2 if in_bf16 else 1e-4
    cases = [(4, split, how, checkpointing) for how, checkpointing in (('full', None), ('adapter', 'true'), ('adapter', 'unsloth'))
             for split in cuts(net, 4)] if len(net.layers) >= 4 else []
    cases += [(2, None, 'full', 'true'), (2, None, 'adapter', None)]
    cases += [(f'zero {stage}', None, how, checkpointing) for stage in (2, 3) for how, checkpointing in (('full', 'true'), ('adapter', 'unsloth'))]
    # MOSS-Image reads [teacher] itself: test/train_tiny_moss.py runs it whole.
    if name != 'moss_image':
        cases += [(stages, None, how, 'true', kind) for kind, how in (('teacher', 'adapter'), ('loop', 'full')) for stages in (4, 2)
                  if len(net.layers) >= stages and (kind != 'loop' or stacks_of(kind_of(name)))]

    if name == 'beers':
        cases += [(f'zero {stage}', None, how, 'true', 'conversations') for stage in (2, 3) for how in ('full', 'adapter')]

    if some:
        # One of each kind.
        cases = [next(case for case in cases if wanted(case)) for wanted in (
            lambda case: case[0] == 4 and case[2] == 'full' and len(case) == 4, lambda case: case[0] == 2,
            lambda case: case[0] == 'zero 3', lambda case: case[-1] == 'loop' or not any(c[-1] == 'loop' for c in cases))] + [
            case for case in cases if case[-1] == 'conversations' and case[2] == 'full']

    @functools.cache
    def reference(copies, how, kind=None):
        if kind == 'loop':
            # On one stage, with the noise of as many copies: test_loop_run.py compares that with autograd alone.
            return on_stages(name, 1, None, how, 'true', looped=True, copies=copies)[:3]
        return one_process(name, copies, how, taught=kind == 'teacher', talks=kind == 'conversations')
    tied = 0
    # The ranks of MOSS-Image agree on how often its blocks run (LayerState.agreed_calls).
    problems = [f'{name}, {what}' for what in order_of_modules(name)] if name != 'moss_image' else []
    for stages, split, how, checkpointing, *kind in cases:
        zero = int(stages[-1]) if isinstance(stages, str) else None
        where = f'{name}, {stages}{" stages" if not zero else ""}{f" cut at {split}" if split else ""}, {how}, checkpointing {checkpointing}' + "".join(f", [{k}]" for k in kind)
        try:
            found = with_zero(name, zero, how, checkpointing, talks=kind == ['conversations']) if zero else on_stages(
                name, stages, split, how, checkpointing, taught=kind == ['teacher'], looped=kind == ['loop'])
            tied += sum(found[4:])
            wrong = compare(name, reference(4 if zero else 4 // stages, how, *kind), found, tolerance)
            del found
            gc.collect()
            end_groups()
        except Exception:
            print(f'FAILED {where}\n{traceback.format_exc()}', flush=True)
            os._exit(1)
        problems += [f'{where}: {w}' for w in wrong]
    print(f'{"WRONG" if problems else "ALIKE"} {name} in {len(cases)} cases, {tied} weights of another stage here', *problems[:12], sep='\n  ', flush=True)
    return not problems


if __name__ == '__main__':
    for op in deepspeed.ops.__compatible_ops__:
        if 'shm' in op.lower():
            deepspeed.ops.__compatible_ops__[op] = False
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, verbose=False)
    names = sys.argv[1:]
    some = '--some' in names
    fine = [run(name, some) for name in names if name != '--some']
    torch.distributed.barrier()
    os._exit(0 if all(fine) else 1)
