"""The core of [loop] (utils/loop): the plan of executions, and turning every model into a looped one."""
import sys
import types
import warnings

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tools import training_speed_models as M
from utils.loop import convert as C
from utils.loop import stacks as S
from utils.loop.layers import LoopLinear, PassEmbedding
from utils.loop.plan import LoopPlan, Segment, stack_executions
from utils.loop.run import LoopRun
from utils.loop.taps import Features, LoopTap

warnings.filterwarnings('ignore')
# One of each kind of network; the others differ in size only.
NETS = [name for name in M.MODELS if name not in (
    'sdxl', 'wan t2v 14B', 'wan i2v 14B', 'wan flf2v 14B', 'cosmos_predict2 14B', 'flux2 klein 4B', 'flux2 klein 9B')]


def model_type(name):
    return 'flux2' if name.startswith('flux2') else name.split()[0]


@pytest.fixture(autouse=True)
def training_attention():
    M.as_in_training('cpu')


def run(net, layers):
    torch.manual_seed(0)
    x = tuple(t.clone() if torch.is_tensor(t) else t for t in net.inputs)
    for layer in layers:
        x = layer(x)
    return (x if torch.is_tensor(x) else x[0]).float()


def plan_of(pipe, kind, segment, keep=lambda n: None, pass_embedding=True):
    counts = C.block_counts(pipe, kind)
    return LoopPlan(kind, counts, {name: stack_executions(n, keep(n), [(0, segment(n))]) for name, n in counts.items()}, pass_embedding)


def test_cosmos_builds_after_a_failed_import_of_its_model(monkeypatch):
    # Without pynvml, the import of its loader fails and leaves the package of the loader loaded.
    package = 'cosmos1.models.diffusion.inference'
    for name in [n for n in sys.modules if n.split('.')[0] == 'cosmos1' or n == 'models.cosmos']:
        monkeypatch.delitem(sys.modules, name)
    left = types.ModuleType(package)
    left.__path__ = [str(M.ROOT / 'submodules' / 'Cosmos' / package.replace('.', '/'))]
    monkeypatch.setitem(sys.modules, package, left)
    monkeypatch.setitem(sys.modules, 'pynvml', None)
    assert M.build_net('cosmos').pipe.name == 'cosmos'


def parameters(pipe, kind):
    return [p for root in C.roots_of(pipe, kind) for p in root.parameters()]


@pytest.mark.parametrize('name', NETS)
def test_every_model_loops(name, monkeypatch):
    """At full rank the looped model is the original; without LoRAs it is its block run again; what the passes share is one
    Parameter that gets all their gradients; and the original comes back untouched."""
    net, kind = M.build_net(name), model_type(name)
    pipe, stacks = net.pipe, S.stacks_of(kind)
    fixed = any(s.fixed_last for s in stacks)
    bf16 = any(p.dtype == torch.bfloat16 for s in stacks for b in s.get(pipe) for p in b.parameters())
    tolerance = 2e-2 if bf16 else 5e-5     # rounding every weight alone moves the bf16 ones by up to 8e-3
    before = {id(p): p.detach().clone() for p in parameters(pipe, kind)}
    with torch.no_grad():
        reference = run(net, pipe.to_layers())
        if kind != 'moss_image':    # with a [teacher] of its own
            # The run that makes a looped model has the original as its teacher.
            x = tuple(t.clone() if torch.is_tensor(t) else t for t in net.inputs)
            for layer in pipe.to_layers():
                x = layer(x)
            assert all(torch.is_tensor(t) for t in pipe.teacher_targets_of(x))

    monkeypatch.setattr(C, 'WORTH_SHARING', 10**9)
    whole = plan_of(pipe, kind, lambda n: Segment(0, 0, n - fixed, 10**6), lambda n: [0, n - 1] if fixed else [0])
    originals = C.convert(pipe, whole)
    assert pipe.loop_plan is whole
    assert any(isinstance(m, LoopLinear) for _, _, b in C.looped_blocks(pipe, kind) for m in b.modules())
    # A pass with a LoRA needs no embedding: it differs from the others as it is.
    assert not any(p.original_name.endswith('loop_pass') for p in parameters(pipe, kind))
    for s in stacks:
        run_blocks = s.get(pipe)
        name_of, first = next((n, m) for n, m in run_blocks[0].named_modules() if isinstance(m, LoopLinear))
        sources = [dict(b.named_modules())[name_of].weight.float() for b in originals[s.name][:len(run_blocks) if not fixed else -1]]
        mean = torch.stack(sources).mean(0)
        assert (first.weight.float() - mean).norm() <= (1e-2 if bf16 else 1e-5) * mean.norm()
    with torch.no_grad():
        out = run(net, pipe.to_layers())
    assert (out - reference).norm() <= tolerance * reference.norm()
    C.restore(pipe, kind, originals)

    # The same Parameter objects at every pass, against the same blocks put there by hand.
    for s in stacks:
        blocks = s.get(pipe)
        s.put(pipe, [blocks[0], blocks[0], *blocks[1:]])
    if not any(s.own or s.offset for s in stacks) and kind != 'chroma':
        with torch.no_grad():
            by_hand = run(net, pipe.to_layers())
    else:
        by_hand = None      # a pass there reads something of its own
    for s in stacks:
        s.put(pipe, originals[s.name])
    C.convert(pipe, plan_of(pipe, kind, lambda n: Segment(0, 0, 2, 0)))
    names = [p.original_name for p in parameters(pipe, kind)]
    assert len(set(names)) == len(names)
    for s in stacks:
        first, second = s.get(pipe)[:2]
        first, second = dict(first.named_parameters()), dict(second.named_parameters())
        for key in first:
            assert (first[key] is second[key]) == (key not in s.own and not key.endswith('loop_pass')), key
    if by_hand is not None:
        with torch.no_grad():
            assert torch.equal(run(net, pipe.to_layers()), by_hand)
    out = run(net, pipe.to_layers())
    embeddings = [p for p in parameters(pipe, kind) if p.original_name.endswith('loop_pass')]
    assert len(embeddings) == 2 * sum(bool(s.condition) for s in stacks)
    out.pow(2).mean().backward()
    assert all(p.grad is not None and p.grad.any() for p in embeddings)
    C.restore(pipe, kind, originals)
    assert pipe.loop_plan is None
    assert all(torch.equal(p, before[id(p)]) for p in parameters(pipe, kind)) and len(before) == len(parameters(pipe, kind))
    with torch.no_grad():
        assert torch.equal(run(net, pipe.to_layers()), reference)


@pytest.mark.parametrize('name', ['flux', 'moss_image'])
def test_shared_gradient_is_the_sum_over_the_passes(name):
    net, kind = M.build_net(name), model_type(name)
    C.convert(net.pipe, plan_of(net.pipe, kind, lambda n: Segment(0, 0, 3, 0), lambda n: [0]))
    stack = S.stacks_of(kind)[-1]
    run(net, net.pipe.to_layers()).pow(2).mean().backward()
    blocks = stack.get(net.pipe)
    key = next(n for n, m in blocks[0].named_modules() if isinstance(m, nn.Linear)) + '.weight'
    together = dict(blocks[0].named_parameters())[key].grad.clone()
    # The same network with a copy of the matrix at every pass.
    for root in C.roots_of(net.pipe, kind):
        root.zero_grad()
    copies = []
    for block in blocks:
        copies.append(nn.Parameter(dict(block.named_parameters())[key].detach().clone()))
        C.set_parameter(block, key, copies[-1])
    run(net, net.pipe.to_layers()).pow(2).mean().backward()
    assert torch.allclose(sum(c.grad for c in copies), together, rtol=1e-4, atol=1e-7)


def test_moss_layers_go_by_the_original_block():
    net = M.build_net('moss_image')
    pipe = net.pipe
    pipe.layer_state.skip_layers = {1}
    C.convert(pipe, plan_of(pipe, 'moss_image', lambda n: Segment(0, 0, n, 10**6), lambda n: [0]))
    layers = [layer for layer in pipe.to_layers() if type(layer).__name__ == 'TransformerLayer']
    assert [layer.position for layer in layers] == [0, 1, 2]
    assert [p.loop_name.split('.')[1] for p in (next(iter(layer.block.norm1.parameters())) for layer in layers)] == ['0', '1', '2']


RATES = {
    'cosmos_predict2 2B': ('self_attn_lr', 'cross_attn_lr', 'mlp_lr', 'mod_lr'), 'anima': ('self_attn_lr', 'mlp_lr', 'llm_adapter_lr'),
    'anima_refiner': ('base_lr', 'self_attn_lr', 'refiner_lr'), 'beers': ('language_model_lr', 'vision_lr', 'head_lr'),
    'iris': ('text_adapter_lr', 'pixel_head_lr'), 'minimax_h3_image': ('blocks_lr', 'token_refiner_lr', 'head_lr'),
    'moss_image': ('attn_lr', 'mlp_lr', 'norm_lr'), 'ideogram4': (), 'ideogram46': ()}


@pytest.mark.parametrize('name', RATES)
def test_a_lora_has_the_learning_rate_of_its_matrix(name, monkeypatch):
    net, kind = M.build_net(name), model_type(name)
    for module in [m for n, m in sys.modules.items() if n.startswith('models.') and hasattr(m, 'is_main_process')]:
        monkeypatch.setattr(module, 'is_main_process', lambda: False)
    keys = RATES[name] or tuple(getattr(net.pipe, 'LR_COMPONENTS', ()))
    net.pipe.model_config.update({key: 1e-5 * (i + 2) for i, key in enumerate(keys)})
    C.convert(net.pipe, plan_of(net.pipe, kind, lambda n: Segment(0, 0, 2, 2)))
    if name == 'moss_image':
        from models.moss_image import LearningRates
        net.pipe.learning_rates = LearningRates(net.pipe.model_config, {'lr': 1e-4})
    weights = parameters(net.pipe, kind)
    groups = net.pipe.get_param_groups(weights)
    rates = {}
    for group in groups:
        for p in group['params']:
            assert p.original_name not in rates
            rates[p.original_name] = group.get('lr', 1e-4)
    assert set(rates) == {p.original_name for p in weights}
    pairs = 0
    for s in S.stacks_of(kind):
        for block in s.get(net.pipe):
            for m in block.modules():
                if isinstance(m, LoopLinear):
                    assert rates[m.loop_down.original_name] == rates[m.loop_up.original_name] == rates[m.weight.original_name]
                    pairs += 1
    assert pairs and len(set(rates.values())) > 1


def test_shared_blocks_have_to_be_alike():
    net = M.build_net('sd3')
    with pytest.raises(ValueError, match='last block'):
        C.convert(net.pipe, plan_of(net.pipe, 'sd3', lambda n: Segment(1, 1, 1), lambda n: [0, n - 1]))
    with pytest.raises(ValueError, match='last block'):
        C.convert(net.pipe, plan_of(net.pipe, 'sd3', lambda n: Segment(0, 0, n, 4), lambda n: [0]))
    net = M.build_net('flux')
    net.pipe.transformer.transformer_blocks[1].extra = nn.Linear(2, 2)
    with pytest.raises(ValueError, match='built differently'):
        C.convert(net.pipe, plan_of(net.pipe, 'flux', lambda n: Segment(0, 0, n, 4), lambda n: [0]))


def test_quantized_weights_are_refused():
    net = M.build_net('flux')
    block = net.pipe.transformer.transformer_blocks[0]
    for p in block.parameters():
        p.requires_grad_(False)
        p.data = p.data.to(torch.int8)
    with pytest.raises(ValueError, match='not quantized'):
        C.convert(net.pipe, plan_of(net.pipe, 'flux', lambda n: Segment(0, 0, 2, 0)))


def test_low_rank_is_the_best_approximation():
    torch.manual_seed(0)
    matrix = torch.randn(96, 80) @ torch.diag(0.9 ** torch.arange(80.)) @ torch.randn(80, 80)
    s = torch.linalg.svdvals(matrix)
    for rank in (4, 60):
        up, down = C.low_rank(matrix, rank)
        assert up.shape == (96, rank) and down.shape == (rank, 80)
        best = s[rank:].square().sum().sqrt()
        assert (matrix - up @ down).norm() <= best * 1.01 + 1e-3
        assert torch.allclose(up.square().sum(0), down.square().sum(1), rtol=1e-3)


def test_a_lora_with_nothing_to_correct_can_learn():
    up, down = C._start_of_lora(torch.zeros(8, 6), 2, seed=1)
    assert not up.any() and down.std() > 0.1
    # The mean of the same matrix three times is off by rounding, which is nothing to correct either; a small difference is.
    matrix = torch.randn(8, 6)
    up, down = C._start_of_lora(matrix * 3 / 3 - matrix * (1 + 1e-7), 2, seed=1, size=matrix.norm())
    assert not up.any() and down.std() > 0.1
    assert C._start_of_lora(1e-4 * matrix, 2, seed=1, size=matrix.norm())[0].any()


def test_a_lora_as_large_as_its_matrix_is_not_made():
    assert C.lora_is_worth(256, (1024, 1024)) and not C.lora_is_worth(257, (1024, 1024)) and not C.lora_is_worth(8, (4096, 9))


def test_the_condition_and_the_pass_embedding_have_to_fit():
    embedding = PassEmbedding(12)
    assert embedding(torch.zeros(2, 12)).shape == (2, 12)
    with pytest.raises(RuntimeError, match='takes 4 numbers'):
        embedding(torch.zeros(2, 4))
    with pytest.raises(RuntimeError, match='wider than'):
        embedding(torch.zeros(2, 16))


# plan

def blocks(executions):
    return [e.block for e in executions]


def test_the_released_looped_ideogram():
    """Block 0, one block 13 times in place of 1 to 13, blocks 14 to 33 (tanmaypatil.com/looped-diffusion)."""
    executions = stack_executions(34, [0, 1, *range(14, 34)], [(0, Segment(1, 1, 13, 512))])
    assert blocks(executions) == [0] + [1] * 13 + list(range(14, 34))
    assert [e.source for e in executions] == list(range(34))
    assert [e.rank for e in executions] == [0] + [512] * 13 + [0] * 20


def test_segments_that_share_a_block():
    """46 blocks, 16 kept, 2-4 three times, 4-6 twice, 13-15 three times."""
    keep = list(range(0, 46, 3))
    executions = stack_executions(46, keep, [(0, Segment(2, 4, 3)), (1, Segment(4, 6, 2)), (2, Segment(13, 15, 3))])
    kept = [0, 1] + [2, 3, 4] * 3 + [4, 5, 6] * 2 + list(range(7, 13)) + [13, 14, 15] * 3
    assert blocks(executions) == [keep[k] for k in kept]
    assert next(e for e in executions if e.block == 12).turns == 5
    sources = [e.source for e in executions]
    assert sources == sorted(sources) and executions[-1].until == 45


def test_the_place_of_a_pass():
    """With a LoRA it starts as the block it stands for, without one it is its own block: Chroma's modulation goes by that. A segment
    that runs once has no LoRA either."""
    [a, b, c] = stack_executions(3, [0], [(0, Segment(0, 0, 3, 4))])
    assert [e.position for e in (a, b, c)] == [0, 1, 2]
    assert [e.position for e in stack_executions(3, [0], [(0, Segment(0, 0, 3))])] == [0, 0, 0]
    once = stack_executions(8, [0, 1, 7], [(0, Segment(0, 2, 1, 4))])
    assert [(e.block, e.position) for e in once] == [(0, 0), (1, 1), (7, 7)] and [e.source for e in once] != [0, 1, 7]


def test_overlapping_segments_divide_what_they_stand_for():
    """Blocks 0, 4 and 8 of 12, the middle one in both segments: 4 to 7 are half the first's, half the second's."""
    executions = stack_executions(12, [0, 4, 8], [(0, Segment(0, 1, 2)), (1, Segment(1, 2, 3))])
    assert blocks(executions) == [0, 4, 0, 4] + [4, 8] * 3
    assert [e.source for e in executions] == [0, 1, 3, 4, 6, 7, 8, 9, 10, 11]
    assert [e.until for e in executions if e.ends_group] == [5, 11]
    # Where the common block stands for itself alone both have it, and the later pass ends there.
    executions = stack_executions(3, None, [(0, Segment(0, 1, 2)), (1, Segment(1, 2, 2, 0, 'each'))])
    assert blocks(executions) == [0, 1, 0, 1, 1, 1, 2, 2]
    assert [i for i, e in enumerate(executions) if e.ends_group] == [5, 7] and [executions[i].until for i in (5, 7)] == [1, 2]


def test_order_each():
    executions = stack_executions(9, [0, 1, 2], [(0, Segment(0, 2, 3, 0, 'each'))])
    assert blocks(executions) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [e.source for e in executions] == list(range(9))
    assert [e.ends_group for e in executions] == [False, False, True] * 3
    group = stack_executions(9, [0, 1, 2], [(0, Segment(0, 2, 3))])
    assert blocks(group) == [0, 1, 2] * 3


@pytest.mark.parametrize('keep, segments, message', [
    ([], [], 'empty'),
    ([1, 0], [], 'increasing'),
    ([0, 9], [], 'has blocks 0 to 5'),
    ([0, 1], [Segment(0, 2, 2)], 'past the last kept block'),
    (None, [Segment(0, 4, 2), Segment(1, 2, 2)], 'inside the other'),
    (None, [Segment(0, 2, 2), Segment(0, 3, 2)], 'inside the other'),
])
def test_plans_that_make_no_sense(keep, segments, message):
    with pytest.raises(ValueError, match=message):
        stack_executions(6, keep, list(enumerate(segments)))


def test_a_plan_survives_its_file():
    executions = stack_executions(6, [0, 1, 4, 5], [(0, Segment(1, 1, 3, 8))])
    plan = LoopPlan('flux', {'double': 6}, {'double': executions}, True)
    again = LoopPlan.from_json(plan.to_json())
    assert again == plan and not plan.differences(again)
    other = LoopPlan('flux', {'double': 6}, {'double': stack_executions(6, None, [])}, True)
    assert 'double' in plan.differences(other)[0]
    assert plan.describe() == ['double: 6 blocks in the original, 4 kept, 6 executions: 0, (1) x3 rank 8, 4, 5']


@pytest.mark.parametrize('name', NETS)
def test_the_hidden_states_of_every_model_reach_their_taps(name):
    """The chain of the original with the hooks, that of the looped model with the taps: every tap finds the states it is compared with,
    and what it returns goes through the blocks, checkpointed as in training, with the same gradients."""
    net, kind = M.build_net(name), model_type(name)
    pipe, teacher = net.pipe, net.pipe.to_layers()
    loop = object.__new__(LoopRun)
    loop.plan, loop.taps = plan_of(pipe, kind, lambda n: Segment(0, 0, 2, 0)), True
    loop.block_classes = {s.name: type(s.get(pipe)[0]).__name__ for s in S.stacks_of(kind) if s.name in loop.plan.stacks}
    loop.features = Features(0.1, sum(e.ends_group for executions in loop.plan.stacks.values() for e in executions))
    loop.listen(teacher)
    C.convert(pipe, loop.plan)
    layers = loop.add_taps(pipe.to_layers())
    assert sum(isinstance(m, LoopTap) for m in layers) == loop.features.count == len(loop.plan.stacks)
    for layer in layers:
        if isinstance(layer, nn.Module):
            layer.train()
    gradients = []
    for checkpointed in (False, True):
        with torch.no_grad():
            run(net, teacher)
        torch.manual_seed(0)
        x = tuple(t.clone() if torch.is_tensor(t) else t for t in net.inputs)
        for layer in layers:
            inside = checkpointed and isinstance(layer, nn.Module) and type(layer).__name__ in pipe.checkpointable_layers
            x = checkpoint(layer, x, use_reentrant=False) if inside else layer(x)
        weights = parameters(pipe, kind)
        for p in weights:
            p.grad = None
        (x if torch.is_tensor(x) else x[0]).float().pow(2).mean().backward()
        gradients.append([p.grad.clone() if p.grad is not None else None for p in weights])
        assert not any(loop.features.queues.values()) and loop.features.metrics.sums[1] == loop.features.count * (1 + checkpointed)
    for one, other in zip(*gradients, strict=True):
        assert (one is None) == (other is None) and (one is None or torch.allclose(one.float(), other.float(), rtol=1e-3, atol=1e-5))


@pytest.mark.parametrize('name, first, second', [('hidream', 'double', 'single'), ('iris', 'double', 'single')])
def test_the_place_of_a_block_among_both_kinds(name, first, second):
    """HiDream gives a single block the text layer after those of all of the original's double blocks, however many of them run now."""
    net = M.build_net(name)
    stacks = {s.name: s for s in S.stacks_of(name)}
    C.convert(net.pipe, plan_of(net.pipe, name, lambda n: Segment(0, 0, 3, 0)))
    plan = net.pipe.loop_plan
    for stack, before in ((first, 0), (second, plan.counts[first])):
        assert [b.loop_position for b in stacks[stack].get(net.pipe)] == [before + e.block for e in plan.stacks[stack]]
        assert [b.loop_until for b in stacks[stack].get(net.pipe)] == [None if e.until is None else before + e.until for e in plan.stacks[stack]]
