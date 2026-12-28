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
from test import beers_fixtures as fx
from tools import training_speed_models as M
from utils.loop import convert as C
from utils.loop import files as F
from utils.loop import stacks as S
from utils.loop.plan import LoopPlan, Segment, stack_executions
from utils.loop.run import LoopRun

warnings.filterwarnings('ignore')


def mixed_plan(pipe, kind, rank=2):
    """Blocks 0-1 twice with a LoRA of `rank`, then block 1 again with the ones after it, sharing all: a block with passes of both
    kinds. A network of the tests with fewer blocks has the first kind only."""
    counts, stacks = C.block_counts(pipe, kind), {}
    for s in S.stacks_of(kind):
        if s.name not in counts:
            continue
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


def test_a_file_with_an_output_head_a_step(tmp_path):
    """MiniMax-H3-Image: ComfyUI's file has the heads of all steps in one matrix, the run the first and what the others add to it."""
    pipe = M.build_net('minimax_h3_image').pipe
    final, plan = pipe.diffusion_model.final_layer, mixed_plan(pipe, 'minimax_h3_image')
    C.convert(pipe, plan)
    out = final.video_out
    final.pdd_steps, pipe.pdd_offsets = 3, (torch.randn(2, *out.weight.shape), torch.randn(2, *out.bias.shape))
    pipe.diffusion_model.pdd_sigmas = [1.0, 0.7, 0.3, 0.0]
    disturb(pipe, 'minimax_h3_image')
    weights = {p.original_name: p.detach().clone() for p in parameters(pipe, 'minimax_h3_image')}
    F.save(pipe, plan, tmp_path, weights)
    assert safetensors.torch.load_file(tmp_path / F.FILE)['final_layer.video_out.weight'].shape[0] == 3 * out.weight.shape[0]
    disturb(pipe, 'minimax_h3_image')
    F.load(pipe, plan, tmp_path)
    assert all(torch.equal(p, weights[p.original_name]) for p in parameters(pipe, 'minimax_h3_image'))


def test_the_trained_refiner_of_an_anima_file_is_not_a_fresh_one(tmp_path, monkeypatch):
    for module in ('utils.loop.run', 'models.base', 'utils.common'):
        monkeypatch.setattr(f'{module}.is_main_process', lambda: False)
    for whole in (True, False):
        pipe = M.build_net('anima_refiner').pipe
        plan = mixed_plan(pipe, 'anima_refiner')
        C.convert(pipe, plan)
        weights = {p.original_name: p.detach().clone() for p in parameters(pipe, 'anima_refiner')}
        folder = tmp_path / str(whole)
        folder.mkdir()
        F.save(pipe, plan, folder, weights)
        if not whole:
            with safetensors.safe_open(str(folder / F.FILE), framework='pt') as f:
                metadata = f.metadata()
            safetensors.torch.save_file({k: v.contiguous() for k, v in weights.items() if 'context_refiner.' not in k}, folder / F.FILE, metadata=metadata)
        again = M.build_net('anima_refiner').pipe
        again._refiner_is_fresh = True      # as where [model] names no trained one
        loop = LoopRun({'model': {'type': 'anima_refiner'}, 'loop': {'path': str(folder)}, 'adapter': {'type': 'lora'}})
        loop.make_plan(again)
        loop.convert(again)
        adapter = {'type': 'lora', 'rank': 2, 'alpha': 2, 'dropout': 0.0, 'dtype': torch.float32}
        if whole:
            again.configure_adapter(adapter)
        else:
            with pytest.raises(RuntimeError, match='ContextRefiner'):
                again.configure_adapter(adapter)


@pytest.mark.parametrize('stages', [1, 2])
def test_a_beers_whose_output_projection_was_trained_apart(stages, tmp_path, monkeypatch):
    """Two stages cannot share the embedding with the output projection: the file has both, and is read on any number of stages."""
    import json as js

    from models import beers_data as bd
    from tools import beers_inference
    M.as_in_training('cpu')
    fx.write_checkpoint(tmp_path / 'original')

    def pipeline(stages, text_loss=True, **keys):
        pipe = fx.make_pipeline(tmp_path / 'original', monkeypatch, text_loss=text_loss)
        pipe.config.update(pipeline_stages=stages, **keys)
        return pipe

    def held(layers):
        return {p.original_name: p.detach().clone() for layer in layers for p in layer.parameters()}
    first = pipeline(2)
    plan = mixed_plan(first, 'beers')
    C.convert(first, plan)
    layers = first.to_layers()
    disturb(first, 'beers')
    with torch.no_grad():
        layers[-1].lm_head_weight.mul_(-0.5)
    fragments = [('image', None, False), ('text', 'q', False), ('text', 'abc', True)]
    pixels = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    features, _ = bd.collate([bd.conversation_item(first.encoder, {'fragments': fragments, 'images': [pixels], 'sizes': [(64, 64)]}, first.build_settings)])
    with torch.no_grad():
        expected = fx.run_layers(layers, features)
    (tmp_path / 'looped').mkdir()
    F.save(first, plan, tmp_path / 'looped', held(layers))

    again = pipeline(stages)
    originals = C.convert(again, plan, start=False)
    assert F.load(again, plan, tmp_path / 'looped') == []
    # A copy of the pipeline (a teacher's) goes by the original's.
    assert not again.tied_head and pipeline(stages).tied_head and again.to_layers()[-1].lm_head_weight.requires_grad
    with torch.no_grad():
        got = fx.run_layers(again.to_layers(), features)
        for a, b in zip(got, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    # The next run has no loss on text, so none of its layers holds the projection.
    without = pipeline(stages, text_loss=False)
    C.convert(without, plan, start=False)
    F.load(without, plan, tmp_path / 'looped')
    layers = held(without.to_layers())
    assert 'lm_head.weight' not in layers
    (tmp_path / 'next').mkdir()
    F.save(without, plan, tmp_path / 'next', layers)
    one, other = (safetensors.torch.load_file(tmp_path / d / F.FILE) for d in ('looped', 'next'))
    assert one.keys() == other.keys() and torch.equal(one['lm_head.weight'], other['lm_head.weight'])
    assert not torch.equal(one['lm_head.weight'], one['model.language_model.embed_tokens.weight'])
    # Another file after it (tools/loop_measure.py), of a run on one stage.
    C.restore(again, 'beers', originals)
    (tmp_path / 'tied').mkdir()
    C.convert(again, plan, start=False)
    F.save(first, plan, tmp_path / 'tied', {k: v for k, v in held(first.to_layers()).items() if k != 'lm_head.weight'})
    F.load(again, plan, tmp_path / 'tied')
    assert again.tied_head and 'lm_head.weight' not in dict(again.transformer.named_parameters())
    runner = beers_inference.Runner(tmp_path / 'original', device='cpu', dtype=torch.float32, looped=tmp_path / 'looped')
    assert torch.equal(runner.lm_head, one['lm_head.weight'])
    assert js.loads((tmp_path / 'original/config.json').read_text())['text_config']['tie_word_embeddings']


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
