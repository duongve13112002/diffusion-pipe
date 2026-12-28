"""[loop] in the engine (utils/loop/run.py, taps.py, ties.py): with one stage and with several in real gloo process groups, the
steps are those of the sum of the losses taken on one process; and the split of the stages puts every tap where its target is."""
import json
import random
import types

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

from utils.loop.plan import LoopPlan, Segment, stack_executions
from utils.loop.taps import feature_loss

WIDTH, BLOCKS, GAS, STEPS, LR = 6, 5, 2, 3, 0.05
FEATURE_WEIGHT, DATA_WEIGHT, LAM = 0.3, 0.5, 0.7
# The teacher fades: its last step has none of it.
DECAY_STEPS = 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return x + torch.tanh(self.linear(x))


class Layer(nn.Module):
    """A pipeline's layer around a block."""
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return self.block(x)


class First(nn.Linear):
    def forward(self, x):
        return super().forward(x[0] if isinstance(x, tuple) else x)


def original():
    torch.manual_seed(1)
    return [First(WIDTH, WIDTH), *[Layer(Block()) for _ in range(BLOCKS)], nn.Linear(WIDTH, WIDTH)]


def the_plan():
    # Blocks 0-1 twice in place of 0 to 2, then 3 in place of 3 and 4: two places where the states are compared.
    return LoopPlan('toy', {'blocks': BLOCKS}, {'blocks': stack_executions(BLOCKS, [0, 1, 3], [(0, Segment(0, 1, 2, 0))])})


def student():
    layers = original()
    kept = [layers[1 + i].block for i in range(BLOCKS)]
    executions = the_plan().stacks['blocks']
    return [layers[0], *[Layer(kept[e.block]) for e in executions], layers[-1]]


def micro_batches(step):
    g = torch.Generator().manual_seed(7 + step)
    return [(torch.randn(2, WIDTH, generator=g), (torch.randn(2, WIDTH, generator=g), torch.ones(1))) for _ in range(GAS)]


def data_loss(output, label):
    return nn.functional.mse_loss(output, label[0])


def loop_run(stages):
    from utils.loop.run import LoopRun
    run = object.__new__(LoopRun)
    LoopRun.__init__(run, {'model': {'type': 'flux2', 'dtype': 'bfloat16'}, 'teacher': {}, 'pipeline_stages': stages,
                           'loop': {'segments': [{'blocks': 0, 'times': 2, 'stack': 'double'}], 'feature_weight': FEATURE_WEIGHT}})
    run.plan, run.block_classes = the_plan(), {'blocks': 'Block'}
    run.features.count = sum(e.ends_group for e in run.plan.stacks['blocks'])
    return run


def worker(rank, world, stages, init_file, out_dir):
    import os
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank, world_size=world, verbose=False)
    from utils.patches import apply_patches
    apply_patches()
    from utils import model_teacher
    from utils.loop import run as loop_module
    from utils.loop.stacks import Stack
    from utils.pipeline import ManualPipelineModule
    from utils.pipeline_optim import DummyOptimizer
    loop_module.stacks_of = lambda kind: [Stack('blocks', 'blocks')]
    loop = loop_run(stages)
    teacher = model_teacher.ModelTeacher(model_teacher.ModelTeacherConfig(LAM, 'linear', DECAY_STEPS, None), select=lambda out: (out,), device=torch.device('cpu'))
    teacher.layers = original()
    for layer in teacher.layers:
        layer.requires_grad_(False).eval()
    split, teacher_split = loop.splits(teacher.layers)
    loss_fn = model_teacher.wrap_loss_fn(data_loss, teacher, DATA_WEIGHT)
    pipe = ManualPipelineModule(layers=loop.add_taps(student()), num_stages=stages, partition_method='manual', manual_partition_split=split,
                                loss_fn=loss_fn, dynamic_shape=True)
    loop.tie_stages(pipe)
    params = loop.stepped_here(pipe.parameters())
    ds_config = {'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': GAS, 'gradient_clipping': 0.5, 'steps_per_print': 10**9}
    # A stage may have nothing but weights that an earlier one steps (as train.py's get_optimizer).
    optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9) if params else DummyOptimizer()
    engine, *_ = deepspeed.initialize(model=pipe, model_parameters=params, optimizer=optimizer, config=ds_config)
    engine._support_torch_style_backward = True
    loop.after_optimizer()
    pipeline_teacher = None
    if stages > 1:
        loop.listen(teacher.layers, pipe)
        module = ManualPipelineModule(layers=teacher.layers, num_stages=stages, partition_method='manual', manual_partition_split=teacher_split,
                                      loss_fn=None, dynamic_shape=True)
        teacher_engine, *_ = deepspeed.initialize(model=module, config=dict(ds_config))
        teacher_engine._support_torch_style_backward = True
        pipeline_teacher = model_teacher.TeacherPipeline(teacher, teacher_engine)
    else:
        loop.listen(teacher.layers)
    loop.attach(GAS, None, lambda: (teacher.step, teacher.config))
    result = {'losses': [], 'features': []}
    for step in range(STEPS):
        teacher.set_step(step)
        loop.before_step()
        items = micro_batches(step) if engine.is_first_stage() or engine.is_last_stage() else None
        if pipeline_teacher is not None:
            items = pipeline_teacher.attach(items)
        else:
            # What the dataloader does on one stage.
            items = [(x, (*label, *([torch.zeros(2, WIDTH)] if teacher.finished() else teacher.run((x,))))) for x, label in items]
        result['losses'].append(engine.train_batch(iter(items) if items is not None else None).item())
        loop.after_step()
        result['features'].append(loop.scalars(True).get('train/loop_feature_loss'))
    result['weights'] = {str(i): {k: v.tolist() for k, v in layer.state_dict().items()}
                         for i, layer in enumerate(pipe._layer_specs) if pipe.stage_owner(i) == engine.stage_id and isinstance(layer, nn.Module)}
    result['stage'], result['tied'] = engine.stage_id, len(loop.ties.weights) if loop.ties is not None else 0
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(result, f)


def expected():
    """The same training with autograd alone: one loss with all of its terms."""
    layers, teacher, executions = student(), original(), the_plan().stacks['blocks']
    params = list({id(p): p for layer in layers for p in layer.parameters()}.values())
    optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9)
    losses, norms, features = [], [], []
    ends = [i for i, e in enumerate(executions) if e.ends_group]
    for step in range(STEPS):
        shown = feature_sum = 0.0
        fade = 1 - step / DECAY_STEPS
        for x, label in micro_batches(step):
            with torch.no_grad():
                states = [x]
                for layer in teacher:
                    states.append(layer(states[-1]))
            h = layers[0](x)
            total = 0.0
            for i, e in enumerate(executions):
                h = layers[1 + i](h)
                if i in ends:
                    target = states[2 + e.until]
                    centred = target - target.mean()
                    inside = centred.abs() <= 2 * centred.square().mean().sqrt()
                    total = total + (((h - target) * inside).square().sum() / (centred.square() * inside).sum())
            out = layers[-1](h)
            loss = DATA_WEIGHT * data_loss(out, label) + fade * LAM * nn.functional.mse_loss(out, states[-1])
            ((loss + fade * FEATURE_WEIGHT * total / len(ends)) / GAS).backward()
            shown += loss.item() / GAS
            feature_sum += float(total) / GAS / len(ends)
        norms.append(nn.utils.clip_grad_norm_(params, 0.5).item())
        optimizer.step()
        optimizer.zero_grad()
        losses.append(shown)
        features.append(feature_sum if fade else None)
    return losses, norms, features, layers


@pytest.mark.parametrize('world, stages', [(1, 1), (2, 2), (3, 3), (4, 2)], ids=['one', 'pp2', 'pp3', 'pp2-dp2'])
def test_the_engine_steps_as_the_sum_of_the_losses(world, stages, tmp_path):
    mp.spawn(worker, args=(world, stages, str(tmp_path / 'init'), str(tmp_path)), nprocs=world)
    results = [json.loads((tmp_path / f'{r}.json').read_text()) for r in range(world)]
    losses, norms, features, layers = expected()
    # Clipped at every step: a norm that counts a shared weight on two stages twice would show in the weights.
    assert all(norm > 0.5 for norm in norms)
    # The chain with the taps between the layers.
    order = [0]
    for i, e in enumerate(the_plan().stacks['blocks']):
        order.extend([1 + i, None] if e.ends_group else [1 + i])
    order.append(len(layers) - 1)
    seen = set()
    for r in results:
        assert r['losses'] == pytest.approx(losses, abs=1e-5)
        assert r['features'][-1] is features[-1] is None
        assert r['features'][:-1] == pytest.approx(features[:-1], rel=1e-4)
        for number, state in r['weights'].items():
            if order[int(number)] is not None:
                seen.add(int(number))
                for key, value in layers[order[int(number)]].state_dict().items():
                    assert torch.allclose(torch.tensor(state[key]), value, atol=1e-5), (number, key)
    assert len(seen) == sum(n is not None for n in order)
    if stages > 1:
        assert max(r['tied'] for r in results) >= 2     # the case this is about: a shared weight on two stages


def ties_worker(rank, init_file, out_dir):
    import torch.distributed as dist
    from utils.loop.run import LoopRun
    from utils.loop.ties import StageTies
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    trained, frozen, unused = (nn.Parameter(torch.full((2,), float(10 * n + rank))) for n in range(3))
    layers = [nn.ParameterList([trained, frozen, unused]) for _ in range(2)]
    own = nn.Parameter(torch.zeros(1))
    module = types.SimpleNamespace(_layer_specs=layers, stage_owner=lambda i: i, stage_id=rank, parameters=lambda: [trained, frozen, unused],
                                   _grid=types.SimpleNamespace(data_parallel_size=1, stage_to_global=lambda stage_id, data: stage_id))
    run = object.__new__(LoopRun)
    run.ties = ties = StageTies(module)
    stepped = [p is own for p in run.stepped_here([own, trained, frozen, unused])]
    ties.broadcast()
    if rank == 0:
        frozen.requires_grad_(False)    # its group has a learning rate of 0, which the stage that steps it knows
    run.after_optimizer()
    trained.grad = torch.ones(2)
    if rank == 0:
        unused.grad = torch.ones(2)
    pairs = ties.for_gradients()
    for p, group in pairs:
        dist.all_reduce(p.grad, group=group)
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump({'values': [p.tolist() for p in (trained, frozen, unused)], 'stepped': stepped, 'trained': [p.requires_grad for p in (trained, frozen, unused)],
                   'grads': [p.grad.tolist() for p, _ in pairs]}, f)


def test_the_stages_of_a_shared_weight_agree(tmp_path):
    """The first stage steps it, says whether it is trained, and waits for the gradient of a stage whose passes gave it none."""
    mp.spawn(ties_worker, args=(str(tmp_path / 'init'), str(tmp_path)), nprocs=2)
    first, second = (json.loads((tmp_path / f'{r}.json').read_text()) for r in range(2))
    assert first['stepped'] == [True, False, False, False] and second['stepped'] == [True]
    for found in (first, second):
        assert found['values'] == [[0, 0], [10, 10], [20, 20]] and found['trained'] == [True, False, True]
        assert found['grads'] == [[2, 2], [1, 1]]


def test_a_state_without_elements_takes_no_share():
    """LTX-2 hands an empty audio track along with the pictures."""
    from utils.loop.taps import NAME, Features, LoopTap
    torch.manual_seed(0)
    video, hidden, audio = torch.randn(2, 8, 4), torch.randn(2, 8, 4), torch.zeros(2, 0, 4)
    found = []
    for state in ((0, 1), (0,)):
        features, seen = Features(1.0, 1), {}
        features.metrics.record = seen.update
        features.queues['k'].append([video, audio][:len(state)])
        h = hidden.clone().requires_grad_()
        LoopTap(features, 'k', state)((h, audio))[0].mul(0).sum().backward()
        found.append((float(seen[NAME]), h.grad))
    assert found[0][0] == found[1][0] > 0 and torch.equal(found[0][1], found[1][1]) and found[0][1].any()


def test_a_batch_the_teacher_left_out_takes_its_hidden_states_along():
    """As a second pipeline the teacher runs for it too: what it put down is not the next batch's."""
    from models.moss_image import has_references
    from utils.loop.taps import NAME, Features, LoopTap
    hidden, sizes = torch.randn(2, 8, 4), torch.ones(2, 1, 2, dtype=torch.int64)
    features, seen = Features(1.0, 1), []
    features.skips, features.metrics.record = has_references, lambda values: seen.append(float(values[NAME]))
    tap = LoopTap(features, 'k', (0,))
    features.queues['k'].extend([[torch.randn(2, 8, 4)], [hidden.clone()]])
    with_references = (hidden.clone().requires_grad_(), sizes)
    assert tap(with_references) is with_references and not seen
    tap((hidden.clone().requires_grad_(), torch.ones(2, 3)))
    assert seen == [0.0] and not features.queues['k']
    # On one stage it did not run for it, and there is nothing to take.
    assert tap(with_references) is with_references


def test_two_stacks_with_one_class_of_blocks_and_as_many_of_them():
    """HiDream's: told apart by the layers they lie in, in the order of the chain."""
    from utils.loop.run import layers_of_blocks

    class Other(Layer):
        pass
    chain = [nn.Linear(2, 2), *[Layer(Block()) for _ in range(3)], *[Other(Block()) for _ in range(3)]]
    classes = {'double': 'Block', 'single': 'Block'}
    assert layers_of_blocks(chain, classes, {'double': 3, 'single': 3}) == {'double': [1, 2, 3], 'single': [4, 5, 6]}
    with pytest.raises(RuntimeError, match='no layer for each'):
        layers_of_blocks(chain, classes, {'double': 3, 'single': 4})


def test_the_gradient_of_the_feature_loss():
    torch.manual_seed(0)
    hidden, target = torch.randn(2, 5, 8, requires_grad=True), torch.randn(2, 5, 8)
    target[..., 0] *= 100       # a channel far from the others takes no part
    loss, gradient = feature_loss(hidden.detach(), target)
    inside = (target - target.mean()).abs() <= 2 * (target - target.mean()).square().mean().sqrt()
    assert 0 < (~inside).sum() < inside.numel()
    by_hand = ((hidden - target) * inside).square().sum() / ((target - target.mean()).square() * inside).sum()
    by_hand.backward()
    assert loss == pytest.approx(by_hand.item()) and torch.allclose(gradient, hidden.grad)
    assert not gradient[~inside].any()


def test_every_tap_is_on_the_stage_of_its_target():
    """Over random plans and numbers of stages, with the student split by weight or as given."""
    from utils.loop.run import LoopRun
    rng = random.Random(0)
    checked = 0
    for trial in range(300):
        blocks = rng.randint(3, 12)
        keep = sorted(rng.sample(range(blocks), rng.randint(1, blocks)))
        a = rng.randint(0, len(keep) - 1)
        b = rng.randint(a, len(keep) - 1)
        segments = [(0, Segment(a, b, rng.randint(2, 5), rng.choice([0, 2]), rng.choice(['group', 'each'])))]
        if b + 1 < len(keep):     # a second one that begins where this ends
            segments.append((1, Segment(b, b + 1, 2, 0, rng.choice(['group', 'each']))) if b > a else (1, Segment(b + 1, b + 1, 2)))
        run = object.__new__(LoopRun)
        run.plan = LoopPlan('toy', {'blocks': blocks},
                            {'blocks': stack_executions(blocks, keep, segments)})
        run.block_classes, run.taps, run.stages = {'blocks': 'Block'}, True, rng.randint(2, 4)
        teacher = [nn.Identity(), nn.Linear(2, 2), *[Layer(Block()) for _ in range(blocks)], nn.Linear(2, 2)]
        chain = run._chain(teacher, {'blocks': list(range(2, 2 + blocks))})
        if run.stages > len(chain):
            continue
        given = None if trial % 2 else sorted(rng.sample(range(1, len(chain)), run.stages - 1))
        student_split, teacher_split = run.splits(teacher, given)
        assert teacher_split == sorted(teacher_split) and 0 <= teacher_split[0] and teacher_split[-1] <= len(teacher)
        for position, (kind, number, _) in enumerate(chain):
            if kind == 'tap':
                stage = sum(position >= cut for cut in student_split)
                assert stage == sum(number >= cut for cut in teacher_split), (chain, student_split, teacher_split)
                checked += 1
    assert checked > 300


def test_a_run_without_its_teacher_has_the_stages_it_had_with_it():
    """After the teacher's decay a resumed run does not load it, and the checkpoint goes with the stages."""
    run, layers = loop_run(2), original()
    run.plan, run.block_classes = the_plan(), {'blocks': 'Block'}
    with_teacher = run.splits(original())[0]
    model = types.SimpleNamespace(to_layers=lambda: layers)
    assert run.split_without_teacher(model, 'parameters', None) == run.split_without_teacher(model, 'Parameters', None) == with_teacher
    # Settled by the teacher that is there, or by the config.
    assert run.split_without_teacher(None, 'parameters', [2]) == [2]
    assert run.split_without_teacher(None, 'uniform', None) is None and run.split_without_teacher(None, 'memory', None) is None
    run.stages = 1
    assert run.split_without_teacher(None, 'parameters', None) is None
    run.stages, run.features.weight = 2, 0.0
    assert run.split_without_teacher(None, 'parameters', None) is None


def test_the_copies_of_the_auxiliary_network_follow_its_steps():
    """dmd trains it with the model's engine, between the model's steps."""
    from utils.turbo.run import TurboRun
    done = []
    ties = types.SimpleNamespace(broadcast=lambda trained_only: done.append(('ties', trained_only)))
    engine = types.SimpleNamespace(module=types.SimpleNamespace(loop_ties=ties), skipped_steps=0, nonfinite_guard=None,
                                   reset_activation_shape=lambda: None, train_batch=lambda items: done.append('step'))
    run = types.SimpleNamespace(plan=types.SimpleNamespace(gradient_accumulation=2), _rates=[], first=False, engine=engine, zero_engine=False,
                                _hand_out=lambda items, size: iter(items), _twin_groups=lambda: [])
    TurboRun._train_fake(run, [], 2)
    assert done == ['step', ('ties', True)] * 2


@pytest.mark.parametrize('rank', [1, 10, 24])
def test_the_log_names_what_is_not_shared_and_what_nothing_replaces(rank):
    from tools import training_speed_models as M
    from utils.loop import convert as C
    pipe = M.build_net('flux').pipe
    run = loop_run(1)
    counts = C.block_counts(pipe, 'flux')
    last = counts['single'] - 1
    # The single block 0 runs for 0 and 1; the double blocks from 1 on are gone and nothing says what for.
    run.plan = LoopPlan('flux', counts, {'double': stack_executions(counts['double'], [0], []),
                                         'single': stack_executions(counts['single'], [0, *range(2, last + 1)], [(0, Segment(0, 0, 2, rank))])})
    run.original = sum(p.numel() for p in pipe.transformer.parameters())
    linears = C.linears_of(pipe.transformer.single_transformer_blocks[0])
    small = sum(not C.lora_is_worth(rank, m.weight.shape) for m in linears.values())
    C.convert(pipe, run.plan)
    text = '\n'.join(run.report(pipe))
    gone = '1' if counts['double'] == 2 else f'1-{counts["double"] - 1}' if counts['double'] > 3 else '1, 2'
    assert f'double: blocks {gone} of the original are not kept and no segment stands for them' in text and 'single: blocks' not in text
    assert f'share {len(linears) - small} matrices' in text and small == {1: 0, 10: 3, 24: 6}[rank]
    assert (f'; {2 * small} more are whole in every pass' in text) == bool(small)


@pytest.mark.parametrize('train, ranks', [('all', (2, 0)), ('looped', (2, 0)), ('lora', (2, 0)), ('lora', (0, 0))])
def test_what_a_run_trains(train, ranks):
    from tools import training_speed_models as M
    from utils.loop import convert as C
    from utils.loop.plan import ADDED
    pipe = M.build_net('z_image').pipe
    run = loop_run(1)
    run.plan = LoopPlan('z_image', C.block_counts(pipe, 'z_image'), {'layers': stack_executions(
        len(pipe.diffusion_model.layers), None, [(0, Segment(0, 0, 2, ranks[0])), (1, Segment(1, 1, 2, ranks[1]))])}, ranks[0] > 0)
    C.convert(pipe, run.plan)
    run.config = {}
    run.settings.train = train
    if not any(ranks):
        with pytest.raises(ValueError, match='leaves nothing to train'):
            run.freeze(pipe)
        return
    run.freeze(pipe)
    network = pipe.diffusion_model
    looped = {id(p) for block in network.layers[:4] for p in block.parameters()}
    parts = {id(p) for n, p in network.named_parameters() if n.endswith(ADDED)}
    assert len(network.layers) >= 5 and parts and looped - parts
    trained = {id(p) for p in network.parameters() if p.requires_grad}
    assert trained == {'all': {id(p) for p in network.parameters()}, 'looped': looped, 'lora': parts}[train]
    # The adapter freezes the model itself.
    for p in network.parameters():
        p.requires_grad_(True)
    run.config = {'adapter': {}}
    run.freeze(pipe)
    assert all(p.requires_grad for p in network.parameters())
