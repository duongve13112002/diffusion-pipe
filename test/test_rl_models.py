"""A rollout, its scores and the training forward on the real layers of every model that has a tiny version in the tests: what
[rl] trains has to be the very prediction the images were made with. test_rl_sampler.py has the models without their networks."""

import importlib
import types

import pytest
import torch

from test import beers_fixtures, test_comfy_equivalence as tiny
from test.test_comfy_equivalence import bare_pipeline, pytorch_attention, run_layers, training_path  # noqa: F401
from test.test_iris import FakeTeacher, ckpt, fake_hub, random_text  # noqa: F401
from test.test_iris import make_pipeline as iris_pipeline
from test.test_preview_models import FLOW, OTHERS, built, importable  # noqa: F401
from test.test_rl_sampler import images_of
from utils.preview import Unsupported, sampling_noise_levels
from utils.rl.features import ModelFeatures
from utils.rl.rewards.base import fill_table
from utils.rl.rewards.candor import Candor
from utils.rl.sampler import PromptImages

every_model = pytest.mark.parametrize('built', FLOW + OTHERS, indirect=True, ids=lambda f: f.__name__)
K = 3


@pytest.fixture(autouse=True)
def main_process(monkeypatch):
    for name in ('models.base', 'models.iris', 'models.moss_image'):
        monkeypatch.setattr(importlib.import_module(name), 'is_main_process', lambda: True)


@every_model
def test_the_datasets_own_picture_is_in_the_samplers_layout(built):  # noqa: F811
    pipe, sample = built
    clean = torch.randn(sample.batches['cond']['latents'].shape)
    for dtype in (torch.float32, torch.bfloat16):
        sample.batches['cond']['latents'] = clean.to(dtype)
        with torch.no_grad(), sampling_noise_levels(pipe):
            torch.testing.assert_close(images_of(pipe, sample).real(), clean.to(dtype).float(), atol=2e-3, rtol=2e-3)


@every_model
def test_several_images_at_once_are_the_inputs_of_each(built):  # noqa: F811
    pipe, sample = built
    with torch.no_grad(), sampling_noise_levels(pipe):
        prompt = images_of(pipe, sample)
        x = torch.randn(K, *prompt.shape)
        for branch in ('cond', 'uncond'):
            together = prompt.denoiser(K).features(x, 0.4, branch)
            alone = [prompt.denoiser(1).features(x[i:i + 1], 0.4, branch) for i in range(K)]
            for n, found in enumerate(together):
                expected = torch.cat([features[n] for features in alone]) if found.ndim and len(found) == K else alone[0][n]
                torch.testing.assert_close(found, expected, atol=1e-5, rtol=1e-4)


@pytest.fixture
def copied_norms(monkeypatch):
    """Blocks that add to their input in place, after layer_norm has read it. The autocast of a GPU run gives it a copy."""
    norm = torch.nn.functional.layer_norm
    monkeypatch.setattr(torch.nn.functional, 'layer_norm', lambda x, *args, **keys: norm(x.clone(), *args, **keys))


def text(tokens, width):
    return {'text_embeds_0': [torch.randn(tokens, width)], 'attention_mask_0': [torch.ones(tokens, dtype=torch.long)]}


def loaded(module, name, model, **values):
    pipe = bare_pipeline(getattr(importlib.import_module(f'models.{module}'), name), model, values.pop('model_config', None))
    for key, value in values.items():
        setattr(pipe, key, value)
    return pipe


def check(pipe, layers, batch, null, size, references=(), features=True, run_model=run_layers, **settings):
    """features: whether features = 'model' works for this model."""
    module = torch.nn.ModuleList([layer for layer in layers if isinstance(layer, torch.nn.Module)])
    for p in module.parameters():
        p.requires_grad_(p.is_floating_point())
    batch = {'mask': None, 'caption': ['a cat'], **batch}
    null = {**batch, 'caption': [''], **null}
    settings = {**pipe.preview_settings(bool(references)), 'steps': 4, 'cfg': 1.0, **settings}
    for key in pipe.preview_unused:
        settings.pop(key, None)

    def network(inputs):
        found = run_model(layers, tuple(t.clone() for t in inputs))
        return found if torch.is_tensor(found) else found[0]

    def forward(inputs, *branch):
        with pipe.rl_branch(*branch):
            return network(inputs).float().detach()

    with torch.no_grad(), sampling_noise_levels(pipe):
        module.eval()
        prompt = PromptImages(pipe, batch, null, size, settings, list(references), 0,
                              {'method': 'rdm', 'rollout_batch_size': 2, 'seed': 3})
        images = prompt.make(forward, K, keep=range(len(prompt.levels)))
        assert images.isfinite().all() and len(prompt.levels) >= 1 and prompt.real().shape[1:] == images.shape[1:]
        # The images differ, or there is nothing to compare.
        assert (images[0] - images[1]).abs().max() > 1e-3
        judge = Candor(fill_table('candor', {'probes': 2, 'levels': [0.6]}, Candor.defaults), 'candor')
        assert judge.measure(prompt, forward).isfinite().all()

    module.train()
    trained = [p for p in module.parameters() if p.requires_grad]
    for state in prompt.states:
        with torch.no_grad(), sampling_noise_levels(pipe), prompt.conditioning():
            inputs = prompt.denoiser(K).features(state.x, state.quantile, 'cond')
        with torch.enable_grad():
            found = network(inputs)
            found.float().square().mean().backward()
        with torch.no_grad(), sampling_noise_levels(pipe):
            again = prompt.in_target_layout(found.detach(), K)
        # The rollout went two images at a time, training takes all three.
        assert (again - state.y).abs().max() <= 5e-3 * state.y.abs().max().clamp(min=1e-6)
    gradients = [p.grad for p in trained if p.grad is not None]
    assert gradients and all(grad.isfinite().all() for grad in gradients) and any(grad.any() for grad in gradients)

    with torch.no_grad(), sampling_noise_levels(pipe):
        module.eval()
        tap = ModelFeatures(pipe, types.SimpleNamespace(forward_funcs=layers), torch.device('cpu'), None, 0.5)
        if not features:
            with pytest.raises(Unsupported):
                tap.of(prompt, 1)
            return
        found, back = tap.of(prompt, 1)
        change, step, small = torch.randn_like(found), torch.randn_like(images), 1e-2
        ends = []
        for sign in (1, -1):
            prompt.images = images + sign * small * step
            ends.append(tap.of(prompt, 1)[0].double())
        measured = float(((ends[0] - ends[1]) * change).sum()) / (2 * small)
        assert float((back(change) * step).sum()) == pytest.approx(measured, rel=0.05, abs=0.02 * float(change.norm()))


def test_ideogram4():
    pipe = loaded('ideogram4', 'Ideogram4Pipeline', tiny.tiny_ideogram4())
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 128, 4, 6), **text(7, 24)}, text(2, 24), (96, 64, 1))


def test_ideogram46_with_references():
    pipe = loaded('ideogram46', 'Ideogram46Pipeline', tiny.tiny_ideogram46())
    pictures = {'control_latents': [torch.randn(128, 4, 6)], 'control_latents_2': [torch.randn(128, 2, 4)]}
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 128, 4, 6), **pictures, **text(9, 24)}, text(5, 24), (96, 64, 1),
          references=['a', 'b'])


def test_z_image():
    pipe = loaded('z_image', 'ZImagePipeline', tiny.tiny_z_image())
    for size in ((96, 64, 1), (128, 64, 1)):
        latents = torch.randn(1, 16, size[1] // 8, size[0] // 8)
        check(pipe, pipe.to_layers(), {'latents': latents, **text(9, 24)}, text(3, 24), size)


def test_krea2():
    pipe = loaded('krea2', 'Krea2Pipeline', tiny.tiny_krea2())
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 16, 1, 8, 12), **text(9, 32)}, text(3, 32), (96, 64, 1))


@pytest.mark.parametrize('dev', [False, True])
@pytest.mark.parametrize('control', [False, True])
def test_flux2(copied_norms, dev, control):
    pipe = loaded('flux2', 'Flux2Pipeline', tiny.tiny_flux2(dev), is_32b=dev)
    pipe.latent_format = types.SimpleNamespace(process_in=lambda x: x)
    pipe.offloader_double = pipe.offloader_single = pipe.offloader
    batch = {'latents': torch.randn(1, 32, 6, 5), **text(9, 24)}
    if control:
        batch['control_latents'] = torch.randn(1, 32, 6, 5)
    check(pipe, pipe.to_layers(), batch, text(3, 24), (80, 96, 1), references=['a'] * control, **({'guidance': 4.0} if dev else {}))


def test_ernie_image():
    pipe = loaded('ernie_image', 'ErnieImagePipeline', tiny.tiny_ernie_image())
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 32, 6, 8), **text(9, 24)}, text(3, 24), (128, 96, 1))


def test_qwen_image21():
    pipe = loaded('qwen_image21', 'QwenImage21Pipeline', tiny.tiny_qwen_image21())
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 32, 6, 8), **text(9, 24)}, text(3, 24), (128, 96, 1))


def test_ltx2():
    pipe = tiny.ltx2_pipeline(tiny.tiny_ltx2())
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 16, 3, 4, 6), **text(9, 48)}, text(3, 48), (96, 64, 17))


def test_hunyuan_video_15(copied_norms):
    import comfy.ops
    from comfy.ldm.hunyuan_video.model import HunyuanVideo
    # 33 channels as the real one has, for the first frame of image to video.
    model = tiny.randomize(HunyuanVideo(
        in_channels=33, out_channels=16, vec_in_dim=None, context_in_dim=24, hidden_size=64, mlp_ratio=2.0, num_heads=2, depth=2,
        depth_single_blocks=0, axes_dim=[8, 12, 12], theta=256, patch_size=[1, 2, 2], qkv_bias=True, guidance_embed=False,
        byt5=True, meanflow=False, use_cond_type_embedding=True, vision_in_dim=None, meanflow_sum=False, dtype=torch.float32,
        operations=comfy.ops.manual_cast))
    pipe = loaded('hunyuan_video_15', 'HunyuanVideo15Pipeline', model)

    def words(n):
        return {'text_embeds': [torch.randn(n, 24)], 'attention_mask': [torch.ones(n, dtype=torch.bool)],
                'byt5_embeds': [torch.randn(3, 1472)], 'byt5_attention_mask': [torch.ones(3, dtype=torch.bool)]}
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 16, 3, 4, 6), **words(6)}, words(2), (96, 64, 9))


def test_minimax_h3_makes_and_trains_clips_without_sound(capsys):
    pipe = tiny.minimax_pipeline(tiny.tiny_minimax_pair()[0])
    pipe.is_video_vae, pipe.name = True, 'minimax_h3'
    row = {'latents': torch.randn(1, 24, 2, 4, 6), 'audio_latents': [torch.randn(1, 32, 2, 5)], **text(9, 40)}
    batch = pipe.rl_row(row)
    assert batch['audio_latents'] == [None] and row['audio_latents'][0] is not None
    assert 'the sound of the clips ignored' in capsys.readouterr().out
    assert pipe.rl_row(batch) is batch
    check(pipe, pipe.to_layers(), batch, text(3, 40), (96, 64, 5))


def tags(n):
    return {'token_tags_0': [torch.ones(n, dtype=torch.long)]}


@pytest.mark.parametrize('module', ['minimax_h3_image', 'p_h3_image'])
def test_h3_images_with_references(module):
    fixtures = importlib.import_module(f'test.test_{module}')
    if module == 'p_h3_image':
        pipe = fixtures.ph3_pipeline(fixtures.tiny_pair()[0])
        pictures = {'control_latents': [torch.randn(24, 1, 4, 6)]}
    else:
        pipe = fixtures.image_pipeline(fixtures.tiny_pair(1)[0])
        pictures = {'control_latents': [torch.randn(24, 1, 4, 6)], 'control_latents_2': [torch.randn(24, 1, 2, 4)]}
    check(pipe, pipe.to_layers(), {'latents': torch.randn(1, 24, 1, 4, 6), **text(9, 40), **tags(9), **pictures},
          {**text(3, 40), **tags(3)}, (96, 64, 1), references=['a', 'b'][:len(pictures)])


@pytest.mark.parametrize('references', [0, 2])
def test_moss_image(references):
    from models import moss_image
    fixtures = importlib.import_module('test.test_moss_image')
    pipe = fixtures.loaded_pipeline(fixtures.tiny_reference())
    pipe.noise_sampler = moss_image.NoiseLevelSampler('logit_normal', -1.09, 1.0, 1.0, 0.1, 1.0, 0.1, 0.9)
    pipe.distill = None
    batch = {'latents': torch.randn(1, 128, 4, 6), 'prompt_embeds': [torch.randn(9, 48)]}
    if references:
        batch.update(control_latents=[torch.randn(128, 4, 6)], control_latents_2=[torch.randn(128, 2, 4)])
    check(pipe, pipe.to_layers(), batch, {'prompt_embeds': [torch.randn(3, 48)]}, (96, 64, 1), references=['a', 'b'][:references])


def test_iris(ckpt, fake_hub):  # noqa: F811
    pipe = iris_pipeline(ckpt[0], cache_text_embeddings=True)
    pipe.load_diffusion_model()
    embeds, _ = random_text(2, [3, 7])
    pixels = (torch.rand(1, 3, 32, 48) * 255).to(torch.uint8)
    check(pipe, pipe.to_layers(), {'latents': pixels, 'prompt_embeds': [embeds[1, :7]]}, {'prompt_embeds': [embeds[0, :3]]}, (48, 32, 1))


def test_anima_refiner():
    from models.cosmos_predict2 import CosmosPredict2Pipeline
    from test.test_anima_refiner_training import build_dit, build_layers
    from test.test_preview_models import bare
    pipe = bare(CosmosPredict2Pipeline, {'min_t': 0.2}, cache_text_embeddings=True, use_context_refiner=True, teacher=None,
                name='anima')

    def words(n):
        return {'prompt_embeds': torch.randn(1, 12, 96), 'attn_mask': (torch.arange(12) < n)[None].long()}
    check(pipe, build_layers(build_dit()), {'latents': torch.randn(1, 16, 1, 8, 12), **words(9)}, words(1), (96, 64, 1))


@pytest.mark.parametrize('references', [0, 1])
def test_beers(tmp_path, monkeypatch, references):
    from test.test_beers_pipeline import u8
    beers_fixtures.write_checkpoint(tmp_path / 'ckpt')
    monkeypatch.setattr('models.beers.is_main_process', lambda *a, **k: False)
    pipe = beers_fixtures.make_pipeline(tmp_path / 'ckpt', monkeypatch)
    batch = {'latents': u8(1, 3, 64, 96)}
    if references:
        batch['control_latents'] = [u8(3, 64, 64)]
    check(pipe, pipe.to_layers(), batch, {}, (96, 64, 1), references=['x'] * references,
          run_model=beers_fixtures.run_layers)
