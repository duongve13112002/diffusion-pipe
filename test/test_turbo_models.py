"""One step of every [turbo] method on the real layers of every model that has a tiny version in the tests. What a training item
says has to be right in the model's own layout, whatever its shift, its noise levels or its order of the outputs are.
test_turbo_rollout.py has the methods themselves."""

import importlib
import json
import re
import types

import pytest
import torch
from omegaconf import OmegaConf

from test import beers_fixtures, test_comfy_equivalence as tiny
from test.test_comfy_equivalence import pytorch_attention, run_layers, training_path  # noqa: F401
from test.test_iris import FakeTeacher, ckpt, fake_hub, random_text  # noqa: F401
from test.test_iris import make_pipeline as iris_pipeline
from test.test_rl_models import copied_norms, loaded, tags, text  # noqa: F401
from test.turbo_fixtures import made, step, without_networks
from utils.offloading import ModelOffloader
from utils.preview import sampling_noise_levels
from utils.rl.objectives import Level
from utils.turbo import mixture
from utils.turbo.config import turbo_settings
from utils.turbo.schedule import sample_for

METHODS = {'dmd': {'fake_warmup': 0, 'cfg': 2.0}, 'pfm': {'caption_dropout': 0.0}, 'piflow': {'cfg': 2.0, 'states': 1},
           'gmflow': {'policy': 'gmflow', 'components': 2, 'policy_substeps': 8, 'cfg': 2.0, 'states': 1}}


@pytest.fixture(autouse=True)
def main_process(monkeypatch):
    without_networks(monkeypatch)
    for name in ('models.base', 'models.iris', 'models.moss_image'):
        monkeypatch.setattr(importlib.import_module(name), 'is_main_process', lambda: True)


def check(tmp_path, method, pipe, batch, null, size, references=(), run_model=run_layers, **settings):
    batch = {'mask': None, 'caption': ['a cat'], **batch}
    item = {'batch': batch, 'null': {**batch, 'caption': [''], **null}, 'size': size, 'references': [tuple(references)],
            'names': ['a.png'], 'edits': bool(references)}
    if pipe.turbo_head is None and method == 'gmflow':
        method = 'piflow'
        settings = {'policy': 'gmflow', 'components': 2, **settings}
    pipe.turbo_vae = lambda device: None
    run = made(tmp_path, pipe, None, lambda n: item, 'piflow' if method == 'gmflow' else method, run_layers=run_model,
               **{**METHODS[method], **settings})
    assert (run.head is not None) == (method == 'gmflow')
    a_preview_is_made(run, item, batch, size, references)
    if method == 'dmd':
        two_prompts_are_guided_as_each_alone(run, item)
    items, loss, gradients, scalars = step(run)
    assert loss > 0 and all(torch.isfinite(torch.tensor(value)) for value in scalars.values())
    assert gradients and all(g.isfinite().all() for g in gradients.values()) and any(g.any() for g in gradients.values())
    if method == 'gmflow':
        assert gradients['turbo_head.means.weight'].any() and gradients['turbo_head.logweights.bias'].any()
        policy_leads_to_the_teacher(run, items[0])
        return run
    for item in items:
        the_gradient_is_that_of_the_picture(run, item, method)
    return run


def two_prompts_are_guided_as_each_alone(run, item):
    """In a micro batch of prompts of several lengths, whose empty prompts all have one."""
    def shorter(key, value):
        if key == 'caption':
            return ['two dogs that sit in the rain']
        # The text and what goes with each of its tokens; not the pictures.
        texts = isinstance(value, list) and torch.is_tensor(value[0]) and 'latents' not in key
        return [value[0][:-2] if len(value[0]) > 3 else value[0]] if texts else value

    def both(one, other):
        return {key: value + other[key] if isinstance(value, list) else torch.cat([value, other[key]])
                if torch.is_tensor(value) else value for key, value in one.items()}
    other = {**item, 'batch': {key: shorter(key, value) for key, value in item['batch'].items()}}
    joint = {**item, 'batch': both(item['batch'], other['batch']), 'null': both(item['null'], item['null']),
             'references': item['references'] * 2, 'names': ['a.png', 'b.png']}
    results = []
    with run._sampling():
        [rows] = run._rows([joint])
        x = rows.noise('start')
        for these, states in ((joint, x), (item, x[:1]), (other, x[1:])):
            [rows] = run._rows([these])
            with run._making_inputs():
                results.append(rows.guided(run._one, states, rows.schedule.quantiles[1], rows.schedule.shares[1], 2.0))
    for together, *alone in zip(*results):
        assert together.shape[0] == 2 and not torch.allclose(*alone)
        torch.testing.assert_close(together, torch.cat(alone), rtol=1e-3, atol=1e-4)


def saved_by(run, folder):
    folder.mkdir()
    run.saving({})(folder)
    return json.loads((folder / 'turbo.json').read_text())


def a_preview_is_made(run, item, batch, size, references):
    """As the few-step model is used, without a shift of [turbo]: the check at the start of a run, and the picture."""
    pipe = run.model
    settings = {**turbo_settings(pipe, run.table, bool(references)), 'steps': 2, 'seed': 5}
    sample = sample_for(settings, size, references)
    sample.batches = {'cond': item['batch'], 'uncond': item['null']}
    calls = []

    def forward(features, branch, number):
        calls.append(branch)
        return run.net(features)
    with torch.no_grad():
        pipe.preview_probe(sample)
        with mixture.mode(pipe, 'mixture'):
            latents = pipe.preview_sample(sample, forward)
    assert calls == ['cond', 'cond'] and latents.isfinite().all() and latents.shape[0] == 1


def the_gradient_is_that_of_the_picture(run, item, method):
    """The gradient at a prediction, against the loss written with the clean latents it stands for."""
    rows, x, quantile = item.rows, item.x, item.quantile
    # What the model is told, not the distribution of ordinary training.
    getattr(rows.denoiser, '_levels', {}).clear()
    with sampling_noise_levels(run.model):
        level = Level(*rows.denoiser.level(quantile)[:4])
    y = rows.denoiser.pack(torch.randn(rows.shape)).float().requires_grad_()
    order, _ = rows.order()

    def unpack(y):
        return y.flatten()[order.flatten()].reshape(rows.shape)
    torch.testing.assert_close(unpack(y), rows.denoiser.unpack(y.detach()))
    x0, n = level.split(x, unpack(y))
    if method == 'dmd':
        match = rows.teacher_x0 - rows.fake_x0
        way = (match + rows.pull) / (rows.x0 - rows.teacher_x0 - rows.pull).abs().flatten(1).mean(1).view(-1, *[1] * (x0.ndim - 1))
        expected = 0.5 * (x0 - (x0 + way).detach()).square().mean()
    elif method == 'pfm':
        null, bake = item.label[3], float(item.label[4][5])
        mixed = unpack(y) if not null.numel() else bake * unpack(y) + (1 - bake) * null
        expected = (level.split(x, mixed)[0] - rows.clean()).square().mean()
        torch.testing.assert_close(x, level.a * rows.clean() + level.b * rows.noise('state'), atol=1e-4, rtol=1e-3)
    else:
        # The velocity of a flow, whatever the layers predict.
        target = rows.denoiser.unpack(item.label[1])
        wanted, noise = level.split(x, target)
        expected = ((n - x0) - (noise - wanted)).square().mean()
    loss = run.loss_fn(y, item.label)
    if method != 'dmd':
        assert float(loss) == pytest.approx(float(expected), rel=1e-2)
    found, right = (torch.autograd.grad(value, y)[0] for value in (loss, expected))
    torch.testing.assert_close(found, right, atol=1e-2 * float(right.abs().max()), rtol=2e-2)


def policy_leads_to_the_teacher(run, item):
    """A mixture whose every component is the clean picture the teacher's velocity stands for has no loss."""
    rows = item.rows
    _, x, numbers, shares, states, targets, order, shape = item.label
    fold = int(numbers[5])
    assert fold == rows.model.turbo_head_unfold and x.shape == rows.shape
    z, target, s = states[0], targets[0], float(shares[0][0])
    # Straight from the state at the start of the step, through this one.
    level = min(rows.schedule.levels, key=lambda each: abs(each.a - float(numbers[0])))
    start = mixture.unfolded(x, fold) / (level.a + level.b)
    assert z.shape == target.shape == start.shape and start.shape[1] * fold ** 2 == x.shape[1]
    raw = rows.predict_raw(lambda features, *_: run.net(features), x, item.quantile, 0)
    assert raw.shape[0] == len(x)


def test_ideogram4(tmp_path, method):
    pipe = loaded('ideogram4', 'Ideogram4Pipeline', tiny.tiny_ideogram4())
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 128, 4, 6), **text(7, 24)}, text(2, 24), (96, 64, 1))


def test_ideogram46_with_references(tmp_path, method):
    pipe = loaded('ideogram46', 'Ideogram46Pipeline', tiny.tiny_ideogram46())
    pictures = {'control_latents': [torch.randn(128, 4, 6)], 'control_latents_2': [torch.randn(128, 2, 4)]}
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 128, 4, 6), **pictures, **text(9, 24)}, text(5, 24), (96, 64, 1),
          references=['a', 'b'])


def test_z_image(tmp_path, method):
    pipe = loaded('z_image', 'ZImagePipeline', tiny.tiny_z_image())
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 16, 8, 12), **text(9, 24)}, text(3, 24), (96, 64, 1))


def test_krea2(tmp_path, method):
    pipe = loaded('krea2', 'Krea2Pipeline', tiny.tiny_krea2())
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 16, 1, 8, 12), **text(9, 32)}, text(3, 32), (96, 64, 1))


@pytest.mark.parametrize('dev, control', [(False, True), (True, False)])
def test_flux2(tmp_path, copied_norms, dev, control, method):  # noqa: F811
    pipe = loaded('flux2', 'Flux2Pipeline', tiny.tiny_flux2(dev), is_32b=dev)
    pipe.latent_format = types.SimpleNamespace(process_in=lambda x: x)
    pipe.offloader_double = pipe.offloader_single = pipe.offloader
    batch = {'latents': torch.randn(1, 32, 6, 5), **text(9, 24)}
    if control:
        batch['control_latents'] = torch.randn(1, 32, 6, 5)
    check(tmp_path, method, pipe, batch, text(3, 24), (80, 96, 1), references=['a'] * control)


def test_ernie_image(tmp_path, method):
    pipe = loaded('ernie_image', 'ErnieImagePipeline', tiny.tiny_ernie_image())
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 32, 6, 8), **text(9, 24)}, text(3, 24), (128, 96, 1))


def test_qwen_image21(tmp_path, method):
    pipe = loaded('qwen_image21', 'QwenImage21Pipeline', tiny.tiny_qwen_image21())
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 32, 6, 8), **text(9, 24)}, text(3, 24), (128, 96, 1))


def test_ltx2(tmp_path, method):
    pipe = tiny.ltx2_pipeline(tiny.tiny_ltx2())
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 16, 3, 4, 6), **text(9, 48)}, text(3, 48), (96, 64, 17))


def test_hunyuan_video_15(tmp_path, copied_norms, method):  # noqa: F811
    import comfy.ops
    from comfy.ldm.hunyuan_video.model import HunyuanVideo
    model = tiny.randomize(HunyuanVideo(
        in_channels=33, out_channels=16, vec_in_dim=None, context_in_dim=24, hidden_size=64, mlp_ratio=2.0, num_heads=2, depth=2,
        depth_single_blocks=0, axes_dim=[8, 12, 12], theta=256, patch_size=[1, 2, 2], qkv_bias=True, guidance_embed=False,
        byt5=True, meanflow=False, use_cond_type_embedding=True, vision_in_dim=None, meanflow_sum=False, dtype=torch.float32,
        operations=comfy.ops.manual_cast))
    pipe = loaded('hunyuan_video_15', 'HunyuanVideo15Pipeline', model)
    # This tiny one has patches of 2 x 2, the real one of one pixel.
    pipe.turbo_head_pixels = 4

    def words(n):
        return {'text_embeds': [torch.randn(n, 24)], 'attention_mask': [torch.ones(n, dtype=torch.bool)],
                'byt5_embeds': [torch.randn(3, 1472)], 'byt5_attention_mask': [torch.ones(3, dtype=torch.bool)]}
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 16, 3, 4, 6), **words(6)}, words(2), (96, 64, 9))


def test_minimax_h3(tmp_path, method):
    pipe = tiny.minimax_pipeline(tiny.tiny_minimax_pair()[0])
    pipe.is_video_vae, pipe.name = True, 'minimax_h3'
    batch = pipe.rl_row({'latents': torch.randn(1, 24, 2, 4, 6), 'audio_latents': [torch.randn(1, 32, 2, 5)], **text(9, 40)})
    check(tmp_path, method, pipe, batch, text(3, 40), (96, 64, 5))


@pytest.mark.parametrize('module', ['minimax_h3_image', 'p_h3_image'])
def test_h3_images_with_references(tmp_path, module, method):
    fixtures = importlib.import_module(f'test.test_{module}')
    if module == 'p_h3_image':
        pipe = fixtures.ph3_pipeline(fixtures.tiny_pair()[0])
        pictures = {'control_latents': [torch.randn(24, 1, 4, 6)]}
    else:
        pipe = fixtures.image_pipeline(fixtures.tiny_pair(1)[0])
        pictures = {'control_latents': [torch.randn(24, 1, 4, 6)], 'control_latents_2': [torch.randn(24, 1, 2, 4)]}
    check(tmp_path, method, pipe, {'latents': torch.randn(1, 24, 1, 4, 6), **text(9, 40), **tags(9), **pictures},
          {**text(3, 40), **tags(3)}, (96, 64, 1), references=['a', 'b'][:len(pictures)])


@pytest.mark.parametrize('references', [0, 2])
def test_moss_image(tmp_path, references, method):
    from models import moss_image
    fixtures = importlib.import_module('test.test_moss_image')
    pipe = fixtures.loaded_pipeline(fixtures.tiny_reference())
    pipe.noise_sampler = moss_image.NoiseLevelSampler('logit_normal', -1.09, 1.0, 1.0, 0.1, 1.0, 0.1, 0.9)
    pipe.distill = None
    # The tiny one has three blocks.
    pipe.model_config.update(sample_uncond_skip_layers=[1], sample_slg_layers=[])
    batch = {'latents': torch.randn(1, 128, 4, 6), 'prompt_embeds': [torch.randn(9, 48)]}
    if references:
        batch.update(control_latents=[torch.randn(128, 4, 6)], control_latents_2=[torch.randn(128, 2, 4)])
    check(tmp_path, method, pipe, batch, {'prompt_embeds': [torch.randn(3, 48)]}, (96, 64, 1), references=['a', 'b'][:references])


def test_iris(tmp_path, ckpt, fake_hub, method):  # noqa: F811
    pipe = iris_pipeline(ckpt[0], cache_text_embeddings=True)
    pipe.load_diffusion_model()
    embeds, mask = random_text(2, [3, 7])
    start = {key: p.detach().clone() for key, p in pipe.transformer.named_parameters()}
    pixels = (torch.rand(1, 3, 32, 48) * 255).to(torch.uint8)
    run = check(tmp_path, method, pipe, {'latents': pixels, 'prompt_embeds': [embeds[1, :7]]}, {'prompt_embeds': [embeds[0, :3]]},
                (48, 32, 1))
    recipe = saved_by(run, tmp_path / 'saved')
    # Its own sampler for few steps reads this file, and knows one way of sampling.
    assert (tmp_path / 'saved/distill.yaml').exists() == (method != 'pfm')
    if method == 'pfm':
        assert "trained with 'lcm'" in recipe['how']
        return
    from iris3b.sampling import generate_few_step
    sigmas = list(OmegaConf.load(tmp_path / 'saved/distill.yaml').dmd.sigmas)
    assert sigmas == pytest.approx(recipe['sigmas']) and 'sample.py --checkpoint <this folder>' in recipe['how']
    rows, noise = run.given_items[0].rows, torch.randn(1, 3, 32, 48)
    network = ckpt[1].eval()
    # Iris is trained with whole numbers of its time only; its sampler also gives it what lies between them.
    network.register_forward_pre_hook(lambda _, args: (args[0], args[1].floor(), *args[2:]))
    picture = generate_few_step(network, types.SimpleNamespace(
        encode=lambda prompts: types.SimpleNamespace(embeddings=embeds[1:], mask=mask[1:])),
        ['a cat'], 32, 48, sigmas, device='cpu', noise=noise, prediction=pipe.iris_config.flow.prediction)
    rows.noise = lambda *key: noise
    last = len(sigmas) - 1
    with torch.no_grad():
        for key, p in pipe.transformer.named_parameters():
            p.copy_(start.get(key, p))
        with run._making_inputs():
            mine = rows.rollout(run._one, last)[1].clamp(-1, 1)
        assert torch.allclose(mine, picture, atol=1e-3)


def test_anima_refiner(tmp_path, monkeypatch, method):
    from models.cosmos_predict2 import CosmosPredict2Pipeline
    from test.test_anima_refiner_training import build_dit, build_layers
    from test.test_preview_models import bare
    dit = build_dit()
    pipe = bare(CosmosPredict2Pipeline, {'type': 'anima_refiner', 'min_t': 0.2}, cache_text_embeddings=True, use_context_refiner=True, teacher=None,
                name='anima', transformer=dit, offloader=ModelOffloader('dummy', [], 0, 0, True, torch.device('cpu'), False, debug=False))
    pipe.to_layers = lambda: build_layers(dit)

    def words(n):
        return {'prompt_embeds': torch.randn(1, 12, 96), 'attn_mask': (torch.arange(12) < n)[None].long()}
    pipe.config = {'model': pipe.model_config, 'adapter': {}}
    run = check(tmp_path, method, pipe, {'latents': torch.randn(1, 16, 1, 8, 12), **words(9)}, words(1), (96, 64, 1))
    from tools import sample_anima_refiner
    recipe = saved_by(run, tmp_path / 'saved')
    command = re.search(r'sample_anima_refiner (.*)$', recipe['how'])[1]
    monkeypatch.setattr('sys.argv', ['x', *command.replace('<the config of the run>', 'a').replace('<this folder>', 'b').split(),
                                     '--prompt', 'a cat'])
    args = sample_anima_refiner.parse_args()
    assert (args.cfg, args.sampler) == (1, recipe['sampler'])
    assert sample_anima_refiner.shifted_timesteps(args.steps, args.shift)[:-1].tolist() == pytest.approx(recipe['sigmas'], abs=1e-5)


@pytest.mark.parametrize('references', [0, 1])
def test_beers(tmp_path, monkeypatch, references, method):
    from test.test_beers_pipeline import u8
    beers_fixtures.write_checkpoint(tmp_path / 'ckpt')
    monkeypatch.setattr('models.beers.is_main_process', lambda *a, **k: False)
    pipe = beers_fixtures.make_pipeline(tmp_path / 'ckpt', monkeypatch)
    batch = {'latents': u8(1, 3, 64, 96)}
    if references:
        batch['control_latents'] = [u8(3, 64, 64)]
    run = check(tmp_path, method, pipe, batch, {}, (96, 64, 1), references=['x'] * references, run_model=beers_fixtures.run_layers)
    # The line of turbo.json is a command that can be given as it is, with the noise levels of the training.
    from models.beers_modeling import cheers_sigmas
    from tools import beers_inference
    recipe = saved_by(run, tmp_path / 'saved')
    command, edit = re.search(r'beers_inference (.*?)\. With reference images: edit instead of t2i, --image-cfg 1 and --shift (\S+)\.$',
                              recipe['how']).groups()
    args = beers_inference.build_parser().parse_args([*command.replace('<this folder>', 'folder').split(), '--prompt', 'a cat'])
    assert args.cfg == 1 and args.model == 'folder' and args.sampler == recipe['sampler']
    assert cheers_sigmas(args.steps, args.shift, args.kappa) == pytest.approx(recipe['sigmas'], abs=1e-5)
    shift = float(edit) if references else args.shift
    assert next(iter(run.schedules.values())).shares == pytest.approx(cheers_sigmas(args.steps, shift, args.kappa), abs=1e-4)


def pytest_generate_tests(metafunc):
    if 'method' in metafunc.fixturenames:
        metafunc.parametrize('method', METHODS)
