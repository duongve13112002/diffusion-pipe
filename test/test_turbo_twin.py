"""utils/turbo/twin.py: one engine that alternates the optimizer steps of a student and of a second network has to reach, bit for
bit, what two engines reach that train each of the two alone, in processes of their own, over the same batches."""

import contextlib
import itertools
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# The CPU shims, in the spawned processes too.
from test import conftest  # noqa: F401
from utils.turbo.twin import Twin

WIDTH = 8
LAYERS = 4
ROWS = 2


class Block(torch.nn.Module):
    """Computes in its weights' dtype, as the models' own layers do."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.linear = torch.nn.Linear(WIDTH, WIDTH)
        self.norm = torch.nn.LayerNorm(WIDTH)

    def forward(self, x):
        dtype = self.norm.weight.dtype
        return x + torch.tanh(self.linear(self.norm(x.to(dtype)))).to(x.dtype)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block(i) for i in range(LAYERS))


def build_net(case):
    net = Net()
    if case['dtype'] != 'float32':
        net.to(getattr(torch, case['dtype']))
    if case.get('adapter'):
        import peft
        targets = [n for n, m in net.named_modules() if isinstance(m, torch.nn.Linear)]
        torch.manual_seed(7)
        if case['adapter'] == 'lokr':
            config = peft.LoKrConfig(r=2, alpha=2, decompose_factor=-1, target_modules=targets)
        else:
            config = peft.LoraConfig(r=2, lora_alpha=2, target_modules=targets, use_dora=case['adapter'] == 'dora')
        peft.get_peft_model(net, config)
        for p in net.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
    return net


class Loss:
    """One loss object for both networks; what it computes follows whose step it is."""
    fake = False

    def __call__(self, output, target):
        if self.fake:
            return torch.nn.functional.smooth_l1_loss(output.float(), target)
        return torch.nn.functional.mse_loss(output.float(), target)


ROLES = {'student': {'lr': 0.01, 'seed': 1000}, 'fake': {'lr': 0.03, 'seed': 2000}}


def batches(role, replica, count, index, poison=False):
    """The two networks see rows of different lengths, which also change from step to step."""
    g = torch.Generator().manual_seed(ROLES[role]['seed'] + 100 * index + replica)
    length = {'student': 3, 'fake': 5}[role] + index % 2
    out = [(torch.randn(ROWS, length, WIDTH, generator=g), torch.randn(ROWS, length, WIDTH, generator=g))
           for _ in range(count)]
    if poison:
        out[0][0][0, 0, 0] = float('nan')
    return out


def build_optimizer(kind, params, lr, mpu, group=None, stages=1):
    from utils.optimizer_factory import resolve_optimizer_class
    from utils.zero_engine import split_groups_by_dtype
    table = {'type': kind, 'lr': lr}
    if kind in ('adamw', 'adamw8bitkahan', 'adamw8bit'):
        table.update(weight_decay=0.02, betas=[0.8, 0.95])
    if kind == 'genericoptim':
        table.update(muon=True, weight_decay=0.01)
    if kind == 'automagic':
        table['lr'] = lr / 100
    if kind == 'Prodigy':
        table['lr'] = 1.0
    klass, args, kwargs = resolve_optimizer_class(table)
    if kind == 'genericoptim':
        kwargs['mpu'] = mpu
    # Two groups as train.py's: no weight decay on what has one dimension.
    decayed, others = [p for p in params if p.ndim != 1], [p for p in params if p.ndim == 1]
    groups = [{'params': decayed}, {'params': others, 'weight_decay': 0}]
    if kind == 'genericoptim':
        groups[1]['muon'] = False
    groups = split_groups_by_dtype([g for g in groups if g['params']])
    optimizer = klass(groups, *args, **kwargs)
    if kind == 'Prodigy' and stages > 1:
        from utils.pipeline_optim import sync_prodigy
        sync_prodigy(optimizer, group)
    return optimizer


def digest(state):
    """An optimizer's state as plain tensors, in the order of its parameters."""
    out = []
    for key in sorted(state['state'], key=str):
        out.append({name: (value.detach().cpu().clone() if torch.is_tensor(value) and type(value) is torch.Tensor
                           else repr(value))
                    for name, value in sorted(state['state'][key].items()) if not name.startswith('projector')})
    groups = [{k: repr(v) for k, v in g.items() if k != 'params'} for g in state['param_groups']]
    return {'state': out, 'groups': groups}


def worker(rank, case, role, init_file, out_dir):
    torch.set_num_threads(1)
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    world = case['stages'] * case['replicas']
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank,
                               world_size=world, verbose=False)
    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    from utils.step_guard import NonFiniteGuard
    from utils.zero_engine import DEFAULTS, create_engine, gathered
    apply_patches()
    net = build_net(case)
    loss = Loss()
    pipe = ManualPipelineModule(layers=list(net.blocks), num_stages=case['stages'], loss_fn=loss,
                                partition_method='uniform', dynamic_shape=True)
    params = [p for p in pipe.parameters() if p.requires_grad]
    alone = 'student' if role == 'twin' else role
    config = {'train_micro_batch_size_per_gpu': ROWS, 'gradient_accumulation_steps': case['accumulation'],
              'gradient_clipping': case['clip'], 'steps_per_print': 10 ** 9,
              'zero_allow_untested_optimizer': True}
    built = {}

    def factory(model_parameters):
        # Both optimizers here: once the parameters are sharded their shapes are gone.
        model_parameters = list(model_parameters)
        for name in (['student', 'fake'] if role == 'twin' else [role]):
            built[name] = build_optimizer(case['optimizer'][name], model_parameters, ROLES[name]['lr'], pipe.mpu(),
                                          pipe.mpu().get_pipe_parallel_group(), case['stages'])
        return built[alone]

    if case['zero']:
        config['zero_optimization'] = {'stage': case['zero']}
        table = {**DEFAULTS, 'stage': case['zero'], 'param_persistence_threshold': case.get('persistence', 0)}
        engine = create_engine(None, pipe, config, factory, params, table)
    else:
        engine, *_ = deepspeed.initialize(model=pipe, config=config)
        engine._support_torch_style_backward = True
        engine._configure_optimizer(factory, params)

    def scheduler(name):
        warmup, decay = {'student': (3, 0.9), 'fake': (2, 0.8)}[name]
        return torch.optim.lr_scheduler.LambdaLR(built[name], lambda s: min(1, (s + 1) / warmup) * decay ** s)
    engine.lr_scheduler = scheduler(alone)
    guarded = not case['zero']
    if guarded:
        engine.nonfinite_guard = NonFiniteGuard()
    twin = None
    if role == 'twin':
        twin = Twin(engine, params, built['fake'], scheduler('fake'), NonFiniteGuard() if guarded else None,
                    by_content=case.get('by_content', False))

    replica = engine.grid.get_data_parallel_rank()
    losses = {'student': [], 'fake': []}

    def update(name, index):
        loss.fake = name == 'fake'
        poison = guarded and case.get('poison') == (name, index)
        engine.reset_activation_shape()
        value = engine.train_batch(iter(batches(name, replica, case['accumulation'], index, poison)))
        losses[name].append(float(value))

    ratio = case['ratio']
    first = 0
    if case.get('resume'):
        path, state = engine.load_checkpoint(case['resume'], tag='ckpt', load_module_strict=False)
        assert path is not None
        first = state['step']
        if twin is not None:
            state = torch.load(f"{case['resume']}/ckpt/twin_{rank}.pt", weights_only=False)
            assert twin.fits(state) and not twin.fits({**state, 'weights': state['weights'][1:]})
            twin.load_state_dict(state)
    for step in range(first, case['steps']):
        if role in ('twin', 'fake'):
            for i in range(ratio):
                with twin.in_place() if twin else contextlib.nullcontext():
                    update('fake', step * ratio + i)
        if role in ('twin', 'student'):
            update('student', step)
        if case.get('save_at') == step + 1:
            folder = f"{case['save_to']}"
            engine.save_checkpoint(folder, tag='ckpt', client_state={'step': step + 1}, exclude_frozen_parameters=True)
            if twin is not None:
                torch.save(twin.state_dict(), f'{folder}/ckpt/twin_{rank}.pt')

    def weights():
        out = {}
        for name, p in pipe.named_parameters():
            with gathered([p]):
                out[name] = p.detach().cpu().clone()
        return out

    def read(name):
        guard = getattr(engine, 'nonfinite_guard', None)
        optimizer = engine.optimizer.optimizer if case['zero'] else engine.optimizer
        assert optimizer is built[name]
        state = engine.optimizer.state_dict()
        if case['zero']:
            state = state.get('optimizer_state_dict', state.get('base_optimizer_state'))
        if isinstance(state, list) or 'state' not in state:
            # ZeRO-2's own layout of the optimizer's state: the tensors as they are.
            state = {'state': {i: dict(optimizer.state[g['params'][0]]) for i, g in enumerate(optimizer.param_groups)},
                     'param_groups': optimizer.param_groups}
        return {'weights': weights(), 'losses': losses[name], 'lr': [g['lr'] for g in optimizer.param_groups],
                'optimizer': digest(state), 'skipped': guard.skipped if guard else 0,
                'counters': [engine.global_steps, engine.global_samples, engine.skipped_steps]}
    result = {}
    if role == 'twin':
        result['student'] = read('student')
        with twin.in_place():
            result['fake'] = read('fake')
        again = weights()
        result['back'] = all(torch.equal(again[k], v) for k, v in result['student']['weights'].items())
    else:
        result[role] = read(role)
    torch.save(result, f'{out_dir}/{rank}.pt')
    dist.barrier()


CASE = {'zero': 0, 'stages': 1, 'replicas': 1, 'dtype': 'float32', 'adapter': None, 'steps': 3, 'ratio': 2, 'clip': 0.5,
        'accumulation': 2, 'optimizer': {'student': 'adamw', 'fake': 'adamw'}}
_count = itertools.count()


def run(tmp_path, *roles, **case):
    """What every rank of a run of each of these roles comes to. They run at the same time."""
    case, started = {**CASE, **case}, []
    world = case['stages'] * case['replicas']
    for role in roles:
        folder = tmp_path / f'{role}{next(_count)}'
        folder.mkdir()
        started.append((folder, mp.spawn(worker, args=(case, role, str(folder / 'init'), str(folder)), nprocs=world, join=False)))
    for _, processes in started:
        while not processes.join():
            pass
    return [[torch.load(folder / f'{rank}.pt', weights_only=False) for rank in range(world)] for folder, _ in started]


def differences(a, b, path=''):
    """Where two results differ, bit for bit."""
    if torch.is_tensor(a):
        return [] if torch.equal(a, b) else [f'{path} by {(a.float() - b.float()).abs().max():.3g}']
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [f'{path} keys']
        return [d for k in a for d in differences(a[k], b[k], f'{path}/{k}')]
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [f'{path} length {len(a)} {len(b)}']
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f'{path}/{i}')]
    return [] if a == b or (a != a and b != b) else [f'{path} {a} {b}']


KAHAN = {'optimizer': {'student': 'adamw8bitkahan', 'fake': 'adamw8bitkahan'}}
CASES = {
    'one-gpu': {}, 'one-gpu-by-content': {'by_content': True, 'poison': ('student', 1)},
    'pipeline-poisoned-fake': {'stages': 2, 'poison': ('fake', 3)},
    'replicas-bf16': {'dtype': 'bfloat16', 'replicas': 2, **KAHAN},
    'pipeline-lora': {'adapter': 'lora', 'dtype': 'bfloat16', 'stages': 2},
    'zero2-bf16': {'zero': 2, 'replicas': 2, 'dtype': 'bfloat16', **KAHAN},
    'zero2-lora': {'zero': 2, 'replicas': 2, 'dtype': 'bfloat16', 'adapter': 'lora'},
    'zero3': {'zero': 3, 'replicas': 2},
    'zero3-bf16-persistent': {'zero': 3, 'replicas': 2, 'dtype': 'bfloat16', 'persistence': 32, **KAHAN},
    'zero3-lora': {'zero': 3, 'replicas': 2, 'dtype': 'bfloat16', 'adapter': 'lora'},
    **{kind: {'stages': 2, 'optimizer': {'student': kind, 'fake': kind}} for kind in
       ('genericoptim', 'automagic', 'Prodigy', 'ScheduleFreeAdamW')}}


@pytest.mark.parametrize('name', CASES)
def test_one_engine_for_two_networks_is_as_good_as_two(name, tmp_path):
    twin, student, fake = run(tmp_path, 'twin', 'student', 'fake', **CASES[name])
    found = [d for role, alone in (('student', student), ('fake', fake)) for rank in range(len(twin))
             for d in differences(twin[rank][role], alone[rank][role], f'{role}{rank}')]
    assert not found, found[:8]
    assert all(result['back'] for result in twin)
    # The two are different networks by now.
    assert differences(twin[0]['student']['weights'], twin[0]['fake']['weights'])


@pytest.mark.parametrize('case', [{'stages': 2}, {'zero': 2, 'replicas': 2, 'dtype': 'bfloat16'}, {'zero': 3, 'replicas': 2, 'dtype': 'bfloat16'}],
                         ids=['pipeline', 'zero2', 'zero3'])
def test_a_resumed_run_goes_on_exactly(case, tmp_path):
    case = {**case, **KAHAN}
    [whole] = run(tmp_path, 'twin', **case)
    run(tmp_path, 'twin', **{**case, 'steps': 2, 'save_at': 2, 'save_to': str(tmp_path / 'saved')})
    [resumed] = run(tmp_path, 'twin', **case, resume=str(tmp_path / 'saved'))
    for result in whole:
        for role, n in (('student', 2), ('fake', 4)):
            result[role]['losses'] = result[role]['losses'][n:]
    found = differences(whole, resumed)
    assert not found, found[:8]
