"""tools/loop_expand.py, tools/beers_inference.py --looped, and a looped model where an ordinary one belongs."""

import json

import pytest
import safetensors.torch
import torch
from omegaconf import OmegaConf

from test import test_iris as iris
from test.test_beers_inference import ckpt as beers_ckpt
from test.test_beers_inference import runner
from test.test_beers_pipeline import single_process
from test.test_loop_config import ONE, applied, looped  # noqa: F401
from test.test_loop_files import disturb, mixed_plan
from tools import beers_inference, loop_expand
from tools import training_speed_models as M
from utils.loop import convert as C
from utils.loop import files as F
from utils.loop.plan import LoopPlan, Segment, stack_executions


def looped_file(pipe, kind, folder, embeddings=False):
    plan = mixed_plan(pipe, kind)
    C.convert(pipe, plan)
    disturb(pipe, kind)
    with torch.no_grad():
        for _, _, block in C.looped_blocks(pipe, kind):
            if hasattr(block, 'loop_embedding') and not embeddings:
                block.loop_embedding.loop_pass.zero_()
    folder.mkdir()
    F.save(pipe, plan, folder, {p.original_name: p.detach().clone() for root in C.roots_of(pipe, kind) for p in root.parameters()})
    return folder / F.FILE


@torch.no_grad()
def out_of(pipe):
    torch.manual_seed(0)
    layers = pipe.to_layers()
    return iris.run_layers(layers, iris.random_inputs())


def test_an_iris_becomes_an_ordinary_one(tmp_path):
    iris.write_checkpoint(tmp_path / 'original', iris.tiny_raw_config(depth=6, dual_depth=3))
    pipe = iris.make_pipeline(tmp_path / 'original')
    pipe.load_diffusion_model()
    pipe.shift = 7.5
    file = looped_file(pipe, 'iris', tmp_path / 'looped')
    # What the run writes beside it has the blocks that run, those of the pixels too.
    written = OmegaConf.load(tmp_path / 'looped' / 'config.yaml').model
    runs = {name: len(executions) for name, executions in pipe.loop_plan.stacks.items()}
    assert runs['pixel'] != 2 and (written.depth, written.dual_depth, written.pixel.depth) == (runs['double'] + runs['single'], runs['double'], runs['pixel'])
    reference = out_of(pipe)
    arguments = ['--looped', str(tmp_path / 'looped'), '--out', str(tmp_path / 'expanded')]
    loop_expand.main(arguments)
    with pytest.raises(SystemExit, match='exists'):
        loop_expand.main(arguments)
    ordinary = iris.make_pipeline(tmp_path / 'expanded')
    ordinary.load_diffusion_model()
    # What the run set, which the original's config does not say.
    assert ordinary.shift == pipe.shift == 7.5 and ordinary.max_text_length == pipe.max_text_length
    assert len(ordinary.transformer.blocks) == sum(len(pipe.loop_plan.stacks[s]) for s in ('double', 'single')) > 6
    out = out_of(ordinary)
    for a, b in zip(out if isinstance(out, tuple) else (out,), reference if isinstance(reference, tuple) else (reference,), strict=True):
        assert (a - b).norm() <= 1e-4 * b.norm()
    # The original's instead, and none at all.
    loop_expand.main([*arguments[:3], str(tmp_path / 'again'), '--config', str(tmp_path / 'original' / 'config.yaml')])
    assert iris.make_pipeline(tmp_path / 'again').shift != 7.5
    (file.parent / 'config.yaml').unlink()
    with pytest.raises(SystemExit, match='give the config.yaml of the original'):
        loop_expand.main([*arguments[:3], str(tmp_path / 'third')])


@pytest.mark.parametrize('dual_depth', [0, 4], ids=['no double', 'no single'])
def test_an_iris_without_one_kind_of_blocks(dual_depth, tmp_path):
    iris.write_checkpoint(tmp_path / 'original', iris.tiny_raw_config(depth=4, dual_depth=dual_depth))
    pipe = iris.make_pipeline(tmp_path / 'original')
    pipe.load_diffusion_model()
    looped_file(pipe, 'iris', tmp_path / 'looped')
    loop_expand.main(['--looped', str(tmp_path / 'looped'), '--out', str(tmp_path / 'expanded')])
    ordinary = iris.make_pipeline(tmp_path / 'expanded')
    ordinary.load_diffusion_model()
    runs = {name: len(executions) for name, executions in pipe.loop_plan.stacks.items()}
    assert len(ordinary.transformer.blocks) == runs.get('double', 0) + runs.get('single', 0) > 4
    out, reference = out_of(ordinary), out_of(pipe)
    for a, b in zip(out if isinstance(out, tuple) else (out,), reference if isinstance(reference, tuple) else (reference,), strict=True):
        assert (a - b).norm() <= 1e-4 * b.norm()


def test_what_the_tool_refuses(tmp_path):
    iris.write_checkpoint(tmp_path / 'original', iris.tiny_raw_config(depth=6, dual_depth=3))
    with pytest.raises(SystemExit, match='is not a looped model'):
        loop_expand.main(['--looped', str(tmp_path / 'original'), '--out', str(tmp_path / 'x')])
    file = looped_file(M.build_net('krea2').pipe, 'krea2', tmp_path / 'looped', embeddings=True)
    loop_expand.main(['--looped', str(file), '--out', str(tmp_path / 'krea2.safetensors')])
    assert (tmp_path / 'krea2.safetensors').exists()
    with pytest.raises(SystemExit, match='for Iris-3B alone'):
        loop_expand.main(['--looped', str(file), '--out', str(tmp_path / 'x'), '--config', 'config.yaml'])
    file = looped_file(M.build_net('qwen_image21').pipe, 'qwen_image21', tmp_path / 'with', embeddings=True)
    with pytest.raises(SystemExit, match='pass embeddings'):
        loop_expand.main(['--looped', str(file), '--out', str(tmp_path / 'x')])
    assert not (tmp_path / 'x').exists()


@pytest.mark.parametrize('kind', ['chroma', 'hidream'])
def test_blocks_that_read_something_by_their_number(kind, tmp_path):
    """Chroma's take a row of the modulation, HiDream's a layer of the text encoder."""
    def expanded(name, rank, times, keep=None):
        net = M.build_net(kind)
        counts = C.block_counts(net.pipe, kind)
        plan = LoopPlan(kind, counts, {s: stack_executions(n, keep and keep(n), [(0, Segment(0, 0, times, rank))]) for s, n in counts.items()}, False)
        C.convert(net.pipe, plan)
        disturb(net.pipe, kind)
        (tmp_path / name).mkdir()
        F.save(net.pipe, plan, tmp_path / name, {p.original_name: p.detach().clone() for p in net.pipe.diffusion_model.parameters()}
               if hasattr(net.pipe, 'diffusion_model') else {p.original_name: p.detach().clone() for r in C.roots_of(net.pipe, kind) for p in r.parameters()})
        loop_expand.main(['--looped', str(tmp_path / name), '--out', str(tmp_path / name / 'x.safetensors')])
    def without_the_second(n):
        return [0, *range(2, n)]
    with pytest.raises(SystemExit, match='reads the condition by its number.*tools/comfyui_looped'):
        expanded('longer', 2, 2)
    with pytest.raises(SystemExit, match='reads the condition by its number'):
        expanded('as long, the first block again', 0, 2, without_the_second)
    assert not list(tmp_path.rglob('x.safetensors'))
    expanded('as long, in the place of the second', 2, 2, without_the_second)


def test_the_number_of_blocks_written_down_in_an_ltx(tmp_path):
    from comfy import model_detection, utils
    pipe = M.build_net('ltx2').pipe
    count = C.block_counts(pipe, 'ltx2')['blocks']
    pipe.checkpoint_metadata = {'config': json.dumps({'transformer': {'num_layers': count, 'other': 1}, 'vae': {'x': 2}})}
    file = looped_file(pipe, 'ltx2', tmp_path / 'looped')
    loop_expand.main(['--looped', str(file), '--out', str(tmp_path / 'x.safetensors')])
    weights, metadata = utils.load_torch_file(str(tmp_path / 'x.safetensors'), return_metadata=True)
    runs = len(pipe.loop_plan.stacks['blocks'])
    assert runs != count and json.loads(metadata['config']) == {'transformer': {'num_layers': runs, 'other': 1}, 'vae': {'x': 2}}
    assert 'loop' not in metadata
    assert model_detection.detect_unet_config(weights, '', metadata=metadata)['num_layers'] == runs


def test_the_repa_projector_goes_beside_the_looped_model(tmp_path):
    iris.write_checkpoint(tmp_path / 'original')
    pipe = iris.make_pipeline(tmp_path / 'original')
    pipe.load_diffusion_model()
    plan = mixed_plan(pipe, 'iris')
    C.convert(pipe, plan)
    weights = {p.original_name: p.detach().clone() for p in pipe.transformer.parameters()}
    F.save(pipe, plan, tmp_path, {**weights, 'repa.0.weight': torch.ones(2)})
    assert safetensors.torch.load_file(tmp_path / 'repa_projector.safetensors').keys() == {'0.weight'}
    assert F.load(pipe, plan, tmp_path) == []


def test_beers_draws_with_a_looped_model(beers_ckpt, tmp_path, capsys):
    def draw(r):
        return list(r.generate_image('a red fox', width=64, height=64, seed=3, steps=2).getdata())
    trained = runner(beers_ckpt)
    before = draw(trained)
    file = looped_file(trained.pipe, 'beers', tmp_path / 'looped', embeddings=True)
    # The layers hold the blocks they were made of.
    trained.layers = [layer.eval() for layer in trained.pipe.to_layers()]
    reference = draw(trained)
    assert draw(runner(beers_ckpt, looped=file)) == reference != before
    with pytest.raises(ValueError, match='is not a looped model'):
        safetensors.torch.save_file({'a': torch.zeros(1)}, tmp_path / 'other.safetensors')
        runner(beers_ckpt, looped=tmp_path / 'other.safetensors')
    with pytest.raises(SystemExit, match='use one of the two'):
        beers_inference.main(['t2i', '--model', str(beers_ckpt), '--looped', str(file), '--adapter', 'x', '--prompt', 'x'])


def test_a_looped_model_in_the_place_of_an_ordinary_one(tmp_path):
    iris.write_checkpoint(tmp_path / 'original')
    pipe = iris.make_pipeline(tmp_path / 'original')
    pipe.load_diffusion_model()
    file = looped_file(pipe, 'iris', tmp_path / 'looped')
    ordinary = {'model': {'type': 'iris', 'transformer_path': str(tmp_path / 'original'), 'dtype': torch.bfloat16}, 'teacher': {'loss_weight': 1.0}}
    F.refuse_looped_files({**ordinary, 'loop': {'path': str(file)}})
    F.refuse_looped_files({'model': {'diffusion_model': 'no/such.safetensors', 'text_encoders': [{'path': 'x'}]}, 'teacher': True})
    for wrong in ({'model': {'transformer_path': str(tmp_path / 'looped')}}, {'model': {'diffusion_model': str(file)}},
                  {**ordinary, 'teacher': {'path': str(file)}}, {**ordinary, 'turbo': {'teacher_path': str(file)}}):
        with pytest.raises(ValueError, match=r'is a looped model .*in \[loop\]: path'):
            F.refuse_looped_files(wrong)


def test_fused_adapters_are_not_lost_without_a_word(looped, capsys):
    fused = {'type': 'lora', 'fuse_adapters': [{'path': 'x'}]}
    assert applied({'path': looped}, adapter=dict(fused))['adapter'] == {'type': 'lora'}
    assert 'fuse_adapters is ignored with [loop] path' in capsys.readouterr().out
    applied(ONE, adapter=dict(fused))
    assert 'merge_adapters merges them into the original' in capsys.readouterr().out
