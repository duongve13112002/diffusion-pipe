"""One backward pass per micro batch on every pipeline stage (utils/patches.py single_backward_pass), in a real two-stage DeepSpeed
engine (gloo, CPU). Blocks with two streams, so that the first stage has several floating outputs that lead to the same blocks."""

import contextlib
import inspect
import os
import types
from functools import partial

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

WIDTH = 6
LR = 0.1
CUT = 4


class First(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(WIDTH, WIDTH)
        self.vec = nn.Linear(WIDTH, WIDTH)

    def forward(self, inputs):
        img, txt = inputs
        table = torch.linspace(0.5, 1.5, WIDTH).requires_grad_(True)
        # A constant and integers travel to the last stage too.
        return self.lin(img), self.lin(txt), self.vec(txt[:, :1]), table, torch.arange(3)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.out_img, self.out_txt = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.runs = 0

    def forward(self, inputs):
        img, txt, vec, table, ints = inputs
        self.runs += 1
        joint = torch.tanh(self.a(img) + self.b(txt) * vec) * table
        return img + self.out_img(joint), txt + self.out_txt(joint), vec, table, ints


class Tokens(nn.Module):
    """A learned token before the text, as AuraFlow's register tokens."""

    def __init__(self):
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, WIDTH))

    def forward(self, inputs):
        img, txt, *others = inputs
        return img, torch.cat([self.token.repeat(len(txt), 1, 1), txt[:, 1:]], dim=1), *others


class Last(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(WIDTH, WIDTH)

    def forward(self, inputs):
        return self.lin(inputs[0] * inputs[3])


def build(adapter=False, tied=False, tokens=False):
    """First, three blocks | three blocks, Last."""
    torch.manual_seed(0)
    layers = [First(), *(Joint() for _ in range(6)), Last()]
    if tied:
        layers[2].out_img = layers[1].out_img
    if tokens:
        layers.insert(CUT, Tokens())
    if adapter:
        for i, layer in enumerate(layers):
            for name, p in layer.named_parameters():
                p.requires_grad_(isinstance(layer, Joint) and name.startswith('a.'))
    return layers


def loss_fn(output, target):
    return (output - target).square().mean()


def batches(count, rows=2):
    g = torch.Generator().manual_seed(1)
    draw = lambda: torch.randn(rows, 5, WIDTH, generator=g)  # noqa: E731
    return [((draw(), draw()), draw()) for _ in range(count)]


def parameters(layers):
    """The trained ones, a tied one once."""
    return {name: p for name, p in nn.ModuleList(layers).named_parameters() if p.requires_grad}


def expected(micro_batches, rows=2, **kwargs):
    """The weights after one SGD step on the mean loss, by one process without any checkpoint."""
    layers = build(**kwargs)
    for inputs, target in batches(micro_batches, rows):
        x = inputs
        for layer in layers:
            x = layer(x)
        (loss_fn(x, target) / micro_batches).backward()
    # Nothing reads the last block's text: its layer has no gradient.
    assert layers[1].a.weight.grad is not None and layers[-2].out_txt.weight.grad is None
    return {name: (p if p.grad is None else p - LR * p.grad).detach() for name, p in parameters(layers).items()}


CASES = {f'{way}-{what}': dict(way=way, **options)
         for way in (None, 'non-reentrant', 'reentrant', 'unsloth')
         for what, options in {'full': {}, 'adapter': {'adapter': True}, 'tied': {'tied': True}}.items()}
# The last block of each stage without a checkpoint.
CASES |= {f'{way}-part of the blocks': dict(way=way, fraction=0.5) for way in ('non-reentrant', 'reentrant', 'unsloth')}
CASES['one micro batch'] = dict(way='non-reentrant', micro_batches=1)
CASES['released'] = dict(way='non-reentrant', micro_batches=1, release=True)
CASES['released, two micro batches'] = dict(way='reentrant', release=True)
CASES['released, AdamW'] = dict(way='non-reentrant', micro_batches=3, release=True, klass=torch.optim.AdamW)
# A weight whose gradient is a piece of what the next stage sent, right before the cut and with one sample per micro batch.
CASES |= {f'{way}-tokens before the cut': dict(way=way, tokens=True, rows=1, micro_batches=3) for way in (None, 'reentrant')}
# Controls: DeepSpeed's own method.
CASES['DeepSpeed, tokens before the cut'] = dict(way=None, tokens=True, rows=1, micro_batches=3, deepspeed=True)
CASES['DeepSpeed'] = dict(way='non-reentrant', deepspeed=True)
CASES['DeepSpeed, reentrant'] = dict(way='reentrant', deepspeed=True)
CASES['DeepSpeed, released'] = dict(way='non-reentrant', micro_batches=1, release=True, deepspeed=True)


def _run_case(way, micro_batches=2, release=False, deepspeed=False, fraction=1.0, klass=torch.optim.SGD, rows=2,
              **kwargs):
    import deepspeed as ds
    from deepspeed.runtime.pipe.engine import PipelineEngine
    from deepspeed.runtime.pipe.schedule import BackwardPass, ReduceGrads
    from optimizers.gradient_release import GradientReleaseOptimizerWrapper
    from utils.pipeline import ManualPipelineModule
    from utils.unsloth_utils import unsloth_checkpoint
    checkpointing = {}
    if way is not None:
        func = unsloth_checkpoint if way == 'unsloth' else partial(torch.utils.checkpoint.checkpoint, use_reentrant=way == 'reentrant')
        checkpointing = dict(activation_checkpoint_interval=1, activation_checkpoint_func=func, checkpointable_layers=['Joint'],
                             mark_first_stage_inputs=way != 'non-reentrant', checkpoint_fraction=fraction)
    layers = build(**kwargs)
    cut = CUT + bool(kwargs.get('tokens'))
    pipe = ManualPipelineModule(layers=layers, num_stages=2, loss_fn=loss_fn, partition_method='manual', manual_partition_split=[cut],
                                dynamic_shape=True, keep_used_weights=release and micro_batches > 1, **checkpointing)
    mine = {name: p for name, p in parameters(layers).items() if (int(name[0]) >= cut) == pipe.stage_id}
    steps = {name: 0 for name in mine}
    if release:
        # As train.py does for [optimizer] gradient_release.
        optimizers = {name: klass([p], lr=LR, foreach=False) for name, p in mine.items()}

        def step(_, name):
            steps[name] += 1
            optimizers[name].step()
            optimizers[name].zero_grad()
        for name, p in mine.items():
            p.add_ = lambda *a, p=p, **k: p.data.add_(*a, **k)
            p.register_post_accumulate_grad_hook(partial(step, name=name))
        optimizer = GradientReleaseOptimizerWrapper(list(optimizers.values()))
    else:
        optimizer = torch.optim.SGD(list(mine.values()), lr=LR)
    engine, *_ = ds.initialize(model=pipe, model_parameters=list(mine.values()), optimizer=optimizer,
                               config={'train_micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': micro_batches,
                                       'gradient_clipping': 0.0, 'steps_per_print': 10**9})
    engine._support_torch_style_backward = True
    instructions = dict(PipelineEngine._INSTRUCTION_MAP)
    assert inspect.unwrap(instructions[BackwardPass]) is PipelineEngine._exec_backward_pass
    if deepspeed:
        PipelineEngine._INSTRUCTION_MAP[BackwardPass] = PipelineEngine._exec_backward_pass.deepspeed_original
    if release:
        PipelineEngine._INSTRUCTION_MAP[ReduceGrads] = lambda self: None
    engine.train_batch(iter(batches(micro_batches, rows)))
    PipelineEngine._INSTRUCTION_MAP.update(instructions)
    return {'weights': {name: p.detach().clone() for name, p in mine.items()}, 'steps': steps,
            'runs': [layer.runs for layer in layers if isinstance(layer, Joint)][pipe.stage_id * 3:][:3]}


def _worker(rank, folder):
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    torch.set_num_threads(1)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{folder}/init', rank=rank, world_size=2,
                               verbose=False)
    from utils.patches import apply_patches
    apply_patches()
    # An engine makes some seven groups, each with threads of its own: every engine gets the same ones here.
    make, made = deepspeed.comm.new_group, {}

    def group_of(ranks):
        key = tuple(sorted(ranks))
        if key not in made:
            made[key] = make(list(key))
        return made[key]
    deepspeed.comm.new_group = group_of
    torch.save({name: _run_case(**case) for name, case in CASES.items()}, f'{folder}/{rank}.pt')


@pytest.fixture(scope='module')
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp('stages')
    mp.spawn(_worker, args=(str(folder),), nprocs=2)
    ranks = [torch.load(folder / f'{rank}.pt') for rank in range(2)]
    return {name: {'weights': ranks[0][name]['weights'] | ranks[1][name]['weights'], 'steps': ranks[0][name]['steps'],
                   'runs': ranks[0][name]['runs'] + ranks[1][name]['runs']} for name in CASES}


def off(name, got):
    case = CASES[name]
    want = expected(case.get('micro_batches', 2), **{key: case[key] for key in ('rows', 'adapter', 'tied', 'tokens') if key in case})
    assert want.keys() == got.keys()
    return max(float((got[k] - w).abs().max()) for k, w in want.items())


@pytest.mark.parametrize('name', [name for name in CASES if not name.startswith('DeepSpeed') and not name.startswith('released, ')])
def test_the_step_is_that_of_one_process_and_a_block_is_recomputed_once(results, name):
    assert off(name, results[name]['weights']) < 1e-6
    case = CASES[name]
    once = [1] * 6 if case['way'] is None else [2, 2, 1] * 2 if 'fraction' in case else [2] * 6
    assert results[name]['runs'] == [case.get('micro_batches', 2) * n for n in once]


def test_without_the_patch_a_token_loses_the_gradient_of_earlier_micro_batches(results):
    assert off('DeepSpeed, tokens before the cut', results['DeepSpeed, tokens before the cut']['weights']) > 1e-5


def test_deepspeeds_own_method_recomputes_a_block_once_per_output(results):
    assert off('DeepSpeed', results['DeepSpeed']['weights']) < 1e-6
    assert results['DeepSpeed']['runs'] == [6, 6, 6, 4, 4, 4]
    assert min(results['DeepSpeed, reentrant']['runs'][:3]) > 6


def test_gradient_release_steps_a_weight_once_per_micro_batch(results):
    assert set(results['released']['steps'].values()) == {1}
    assert set(results['released, two micro batches']['steps'].values()) == {2}
    # AdamW writes to its weights in a way that autograd sees; the first layer has no checkpoint.
    assert set(results['released, AdamW']['steps'].values()) == {3}
    # DeepSpeed's own method steps on the part of the gradient that came from one output, and goes on with the changed weight.
    assert max(results['DeepSpeed, released']['steps'].values()) > 1
    assert off('DeepSpeed, released', results['DeepSpeed, released']['weights']) > 1e-4


def test_a_backward_finds_the_weights_its_forward_used():
    from utils.pipeline import used_weights_kept
    x = torch.randn(3, WIDTH, requires_grad=True, generator=torch.Generator().manual_seed(0))

    def gradient(step, keep=True):
        torch.manual_seed(0)
        layer, x.grad = nn.Linear(WIDTH, WIDTH), None
        with used_weights_kept(layer) if keep else contextlib.nullcontext():
            out = layer(x)
        with torch.no_grad():
            step(layer.weight)
        out.square().sum().backward()
        return x.grad
    want = gradient(lambda weight: None, keep=False)
    assert torch.equal(gradient(lambda weight: weight.mul_(2)), want)
    assert torch.equal(gradient(lambda weight: weight.data.mul_(2)), want)
    # Without the copy: the wrong gradient, or autograd's error.
    assert not torch.equal(gradient(lambda weight: weight.data.mul_(2), keep=False), want)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        gradient(lambda weight: weight.mul_(2), keep=False)


def test_only_trained_weights_are_copied():
    from utils.pipeline import used_weights_kept
    layer = nn.Linear(WIDTH, WIDTH)
    frozen = nn.Linear(WIDTH, WIDTH).requires_grad_(False)
    x = torch.randn(3, WIDTH, requires_grad=True)
    with used_weights_kept(nn.ModuleList([layer, frozen])):
        out = frozen(layer(x))
    nodes = [out.grad_fn, *(edge[0] for edge in out.grad_fn.next_functions if edge[0])]
    places = {t.data_ptr() for node in nodes for name in dir(node) if name.startswith('_saved_mat')
              for t in [getattr(node, name)] if torch.is_tensor(t)}
    assert frozen.weight.data_ptr() in places and layer.weight.data_ptr() not in places


@pytest.fixture
def engine_class(monkeypatch):
    from utils import patches

    def install(method):
        cls = type('PipelineEngine', (), {'_exec_backward_pass': method, '_INSTRUCTION_MAP': {}})
        monkeypatch.setattr(patches, 'PipelineEngine', cls)
        patches.patch_stage_backward()
        return cls
    return install


def test_a_deepspeed_with_another_backward_is_left_alone(engine_class, capsys):
    def renamed(self, buffer_id):
        for output, gradient in zip(self.outputs, self.gradients):
            output.backward(gradient, retain_graph=True)
    assert engine_class(renamed)._exec_backward_pass.deepspeed_original is renamed
    assert 'WARNING: DeepSpeed' in capsys.readouterr().out

    def already_one(self, buffer_id):
        torch.autograd.backward(tensors=self.outputs, grad_tensors=self.gradients)
    assert engine_class(already_one)._exec_backward_pass.deepspeed_original is already_one
    assert capsys.readouterr().out == ''


def test_the_installed_deepspeed_is_one_the_patch_knows(engine_class, capsys):
    from deepspeed.runtime.pipe import engine
    from utils import patches
    method = inspect.unwrap(getattr(engine.PipelineEngine._exec_backward_pass, 'deepspeed_original',
                                    engine.PipelineEngine._exec_backward_pass))
    assert engine_class(method)._exec_backward_pass.deepspeed_original is method
    assert patches.BackwardPass in patches.PipelineEngine._INSTRUCTION_MAP
    # The second time changes nothing.
    patches.patch_stage_backward()
    assert patches.PipelineEngine._exec_backward_pass.deepspeed_original is method
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('last_stage, partitioned, outputs', [(True, False, 'tuple'), (False, True, 'tuple'), (False, False, 'tensor')])
def test_the_last_stage_a_partitioned_output_and_a_single_tensor_reach_deepspeed_as_they_are(last_stage, partitioned, outputs):
    from utils.patches import single_backward_pass
    seen = []
    outputs = (torch.ones(1), torch.ones(1)) if outputs == 'tuple' else torch.ones(1)
    engine = types.SimpleNamespace(pipe_buffers={'outputs': {0: outputs}}, is_last_stage=lambda: last_stage, is_pipe_partitioned=partitioned)
    single_backward_pass(lambda self, buffer_id: seen.append(self.pipe_buffers['outputs'][buffer_id]))(engine, 0)
    assert seen[0] is outputs


def test_the_gradients_have_to_be_as_many_as_the_floating_outputs():
    from utils.patches import StageOutputs
    x = torch.ones(2, requires_grad=True)
    outputs = StageOutputs([x * 2, x * 3])
    with pytest.raises(AssertionError):
        outputs.backward(gradient=[torch.ones(2)])
    outputs.backward(gradient=[torch.ones(2), torch.ones(2)])
    assert torch.equal(x.grad, torch.full((2,), 5.0))
