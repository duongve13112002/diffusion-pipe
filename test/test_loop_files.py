"""The file of a looped model (utils/loop/files.py): written, read back and turned into an ordinary model, for every model."""
import json
import types
import warnings

import pytest
import safetensors
import torch

from test.test_loop_convert import (  # noqa: F401
    NETS,
    model_type,
    parameters,
    plan_of,
    run,
    training_attention,
)
from tools import training_speed_models as M
from utils.loop import convert as C
from utils.loop import files as F
from utils.loop import stacks as S
from utils.loop.plan import LoopPlan, Segment, stack_executions

warnings.filterwarnings('ignore')


def mixed_plan(pipe, kind, rank=2):
    """Blocks 0-1 twice with a LoRA of `rank`, then block 1 again with the ones after it, sharing all: a block with passes of both
    kinds. A network of the tests with fewer blocks has the first kind only."""
    counts, stacks = C.block_counts(pipe, kind), {}
    for s in S.stacks_of(kind):
        n = counts[s.name]
        free = n - s.fixed_last
        segments = [(0, Segment(0, min(1, free - 1), 2, rank))]
        if free > 2:
            segments.append((1, Segment(1, 2, 2, 0)))
        stacks[s.name] = stack_executions(n, None, segments)
    return LoopPlan(kind, counts, stacks, True)


def disturb(pipe, kind):
    with torch.no_grad():
        for p in parameters(pipe, kind):
            p.add_(0.01 * torch.randn_like(p))


@pytest.mark.parametrize('name', NETS)
def test_a_saved_model_comes_back_and_expands(name, tmp_path):
    net, kind = M.build_net(name), model_type(name)
    pipe = net.pipe
    plan = mixed_plan(pipe, kind)
    originals = C.convert(pipe, plan)
    disturb(pipe, kind)
    with torch.no_grad():
        reference = run(net, pipe.to_layers())
    weights = {p.original_name: p.detach().clone() for p in parameters(pipe, kind)}
    F.save(pipe, plan, tmp_path, weights)
    C.restore(pipe, kind, originals)

    assert F.read_plan(tmp_path) == plan
    C.convert(pipe, plan, start=False)
    assert F.load(pipe, plan, tmp_path) == []
    assert all(torch.equal(p, weights[p.original_name]) for p in parameters(pipe, kind))
    with torch.no_grad():
        # Not bit for bit: a product on the CPU rounds by where in the memory its matrix lies.
        assert (run(net, pipe.to_layers()) - reference).norm() <= 1e-5 * reference.norm()

    # Every block with matrices of its own, by the names the blocks of the looped model give them.
    state = {k: v for k, v in weights.items() if not k.endswith('.loop_pass')}
    with safetensors.safe_open(str(tmp_path / F.FILE), framework='pt') as f:
        prefixes = {name: place['path'] for name, place in json.loads(f.metadata()['loop_blocks']).items()}
    assert set(prefixes) == set(plan.stacks)
    numbers = {}
    out = F.expand(state, plan, prefixes)
    for s in S.stacks_of(kind):
        start = numbers.get(prefixes[s.name], 0)
        for i, block in enumerate(s.get(pipe)):
            loras = {n: m for n, m in block.named_modules() if hasattr(m, 'loop_down')}
            for key, p in block.named_parameters():
                if key.endswith(('loop_down', 'loop_up', 'loop_pass')):
                    continue
                key = key.replace('.base.', '.')
                linear = loras.get(key.removesuffix('.weight'))
                expected = p.float() + linear.loop_up.float() @ linear.loop_down.float() if linear is not None and key.endswith('.weight') else p.float()
                word = 'block' if kind == 'cosmos' else ''
                assert torch.allclose(out.pop(f'{prefixes[s.name]}.{word}{start + i}.{key}').float(), expected, atol=1e-2 if p.dtype == torch.bfloat16 else 1e-6), (i, key)
        numbers[prefixes[s.name]] = start + len(s.get(pipe))
    # What is left has the names it had.
    assert all(torch.equal(v, weights[k]) and 'loop_' not in k for k, v in out.items())
    assert not any(k.startswith(tuple(f'{p}.' for p in prefixes.values())) for k in out)


@pytest.mark.parametrize('ranks', [(100, 2), (2, 100), (100, 2, 0), (2, 0, 100)], ids=str)
def test_passes_that_share_some_matrices_only(ranks, tmp_path):
    """One segment's rank is not worth it for a matrix (its passes keep a whole one each) and another's is: the shared matrix is
    in the file under the first pass that uses it, which need not be the first pass of its block."""
    net = M.build_net('z_image')
    pipe, [n] = net.pipe, C.block_counts(net.pipe, 'z_image').values()
    segments = [(0, Segment(0, 1, 2, ranks[0])), (1, Segment(1, 2, 2, ranks[1]))]
    if len(ranks) == 3:     # a fourth block, and block 2 in the last two segments
        segments = [(0, Segment(0, 1, 2, ranks[0])), (1, Segment(1, 2, 2, ranks[1])), (2, Segment(2, 3, 2, ranks[2]))]
        pipe.diffusion_model.layers.append(C.shell_of(pipe.diffusion_model.layers[0]))
        n += 1
    plan = LoopPlan('z_image', {'layers': n}, {'layers': stack_executions(n, None, segments)}, False)
    C.convert(pipe, plan)
    disturb(pipe, 'z_image')
    weights = {p.original_name: p.detach().clone() for p in parameters(pipe, 'z_image')}
    out = F.expand(weights, plan, {'layers': 'layers'})
    kinds = set()
    for i, block in enumerate(S.stacks_of('z_image')[0].get(pipe)):
        for name, m in block.named_modules():
            if isinstance(getattr(m, 'weight', None), torch.Tensor) and not name.endswith('.base'):
                looped = hasattr(m, 'loop_down')
                kinds.add((name, looped, plan.stacks['layers'][i].rank))
                value = m.weight.float() + (m.loop_up.float() @ m.loop_down.float() if looped else 0)
                assert torch.allclose(out[f'layers.{i}.{name}.weight'].float(), value, atol=1e-2 if m.weight.dtype == torch.bfloat16 else 1e-6), (i, name)
    # The case this is about: a matrix with LoRAs at rank 2 and whole at rank 100.
    assert {('attention.out', True, 2), ('attention.out', False, 100)} <= kinds


def test_pass_embeddings_cannot_be_expanded_and_other_files_are_refused(tmp_path):
    net = M.build_net('flux')
    plan = mixed_plan(net.pipe, 'flux')
    originals = C.convert(net.pipe, plan)
    disturb(net.pipe, 'flux')
    weights = {p.original_name: p.detach().clone() for p in parameters(net.pipe, 'flux')}
    with pytest.raises(ValueError, match='pass embeddings'):
        F.expand(weights, plan, {'double': 'transformer_blocks', 'single': 'single_transformer_blocks'})
    inside = next(k for k in weights if k.endswith('.loop_down'))
    F.save(net.pipe, plan, tmp_path, {k: v for k, v in weights.items() if k != inside})
    with pytest.raises(ValueError, match='1 weights are missing'):
        F.load(net.pipe, plan, tmp_path)
    F.save(net.pipe, plan, tmp_path, {**weights, 'other.weight': torch.zeros(1)})
    with pytest.raises(ValueError, match='1 are not of it'):
        F.load(net.pipe, plan, tmp_path)
    F.save(net.pipe, plan, tmp_path, {**weights, inside: weights[inside][:1]})
    with pytest.raises(ValueError, match='has the shape'):
        F.load(net.pipe, plan, tmp_path)
    with pytest.raises(FileNotFoundError):
        F.read_plan(tmp_path / 'nothing')
    with pytest.raises(ValueError, match='is a looped flux, and this is a z_image'):
        F.load_looped(types.SimpleNamespace(model_config={'type': 'z_image'}), tmp_path)
    C.restore(net.pipe, 'flux', originals)


def test_a_checkpoint_of_another_plan_is_refused(tmp_path):
    def plan(segment):
        return LoopPlan('flux2', {'double': 4}, {'double': stack_executions(4, None, [(0, segment)])}, True)
    F.check_checkpoint(tmp_path, None)
    with pytest.raises(ValueError, match='without .loop.*with it'):
        F.check_checkpoint(tmp_path, plan(Segment(0, 0, 2, 0)))
    F.write_plan(tmp_path, plan(Segment(0, 0, 2, 0)))
    F.check_checkpoint(tmp_path, plan(Segment(0, 0, 2, 0)))
    with pytest.raises(ValueError, match="the blocks of 'double'"):
        F.check_checkpoint(tmp_path, plan(Segment(1, 1, 2, 0)))
    with pytest.raises(ValueError, match='with .loop.*without it'):
        F.check_checkpoint(tmp_path, None)
