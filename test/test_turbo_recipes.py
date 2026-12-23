"""What turbo.json tells people, against ComfyUI's own schedulers: every model through steps of every [turbo] method with a
network that gives a constant."""

import inspect
import json
import re
import types

import comfy.model_base
import comfy.samplers
import comfy.supported_models
import pytest
import safetensors.torch
import torch
from torch import nn

from test.test_preview_models import (built, cosmos, cosmos_predict2, every_model, flux, h3_image, ideogram46,  # noqa: F401
                                      importable, sdxl, sdxl_v, wan)
from test.turbo_fixtures import made, step, without_networks
from utils.preview import sampling_noise_levels
from utils.rl.objectives import Level

METHODS = {'dmd': {'fake_warmup': 0, 'cfg': 2.0}, 'pfm': {'caption_dropout': 0.0}, 'piflow': {'cfg': 2.0, 'states': 2}}
# ComfyUI's class for each fixture.
COMFY = {'flux': 'Flux', 'flux_control': 'Flux', 'chroma': 'Chroma', 'lumina_2': 'Lumina2', 'omnigen2': 'Omnigen2', 'sd3': 'SD3',
         'auraflow': 'AuraFlow', 'hidream': 'HiDream', 'hunyuan_image': 'HunyuanImage21', 'qwen_image': 'QwenImage',
         'qwen_image_control': 'QwenImage', 'cosmos_predict2': 'CosmosT2IPredict2', 'anima': 'Anima', 'ltx_video': 'LTXV',
         'hunyuan_video': 'HunyuanVideo', 'wan': 'WAN21_T2V', 'hunyuan_video_15': 'HunyuanVideo15', 'minimax_h3': 'MiniMaxH3',
         'minimax_h3_image': 'MiniMaxH3Image', 'p_h3_image': 'MiniMaxH3', 'ideogram46': 'Ideogram46', 'moss': 'MOSSImage',
         'z_image': 'ZImage', 'krea2': 'Krea2', 'ernie_image': 'ErnieImage', 'flux2': 'Flux2', 'flux2_dev': 'Flux2',
         'qwen_image21': 'QwenImage21', 'ltx2': 'LTXAV', 'cosmos': 'CosmosT2V', 'sdxl': 'SDXL', 'sdxl_v': 'SDXL'}
# Those ComfyUI samples with other noise levels than a few-step model of theirs is made for, unless it is told.
OTHERWISE = {'hidream', 'wan', 'cosmos_predict2', 'cosmos', 'sdxl', 'sdxl_v', 'ideogram46', 'flux2', 'flux2_dev', 'minimax_h3_image',
             'p_h3_image'}


@pytest.fixture(autouse=True)
def main_process(monkeypatch):
    without_networks(monkeypatch)
    monkeypatch.setattr('utils.turbo.run.is_main_process', lambda: True)


class Constant(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.values = nn.Parameter(0.1 * torch.randn(shape))

    def forward(self, features):
        return self.values.expand(len(features[0]), *self.values.shape[1:]) * 1.0


def trained(tmp_path, built, method, monkeypatch, **settings):  # noqa: F811
    pipe, sample = built
    if type(pipe).__name__ == 'CosmosPredict2Pipeline':
        pipe.model_config['type'] = 'cosmos_predict2'
    elif type(pipe).__name__ == 'PH3ImagePipeline':
        pipe.model_config['timestep_sample_method'] = 'logit_normal'
    elif type(pipe).__name__ == 'MiniMaxH3ImagePipeline':
        pipe.final_layer_module = types.SimpleNamespace(head=None)
    batch = sample.batches['cond']
    batch = {**batch, 'latents': torch.randn(batch['latents'].shape)}
    size = (batch['latents'].shape[-1] * 8, batch['latents'].shape[-2] * 8, 1)
    item = {'batch': batch, 'null': {**batch, 'caption': ['']}, 'size': size, 'references': [()], 'names': ['a'], 'edits': False}
    pipe.turbo_vae = lambda device: None
    for name in ('prepare_block_swap_inference', 'prepare_block_swap_training'):
        monkeypatch.setattr(pipe, name, lambda *args, **kwargs: None)
    with sampling_noise_levels(pipe):
        denoiser = pipe.rl_denoiser({'cond': batch, 'uncond': batch})
        shape = denoiser.pack(denoiser.like).shape
    run = made(tmp_path, pipe, Constant(shape), lambda n: item, method, adapter=True, **{'steps': 4, **METHODS[method], **settings})
    for _ in range(3):
        items, loss, gradients, _ = step(run)
        assert torch.isfinite(torch.tensor(loss)) and all(g.isfinite().all() for g in gradients.values())
    return run


@pytest.mark.parametrize('built', [cosmos, sdxl, sdxl_v, flux], indirect=True, ids=lambda f: f.__name__)
def test_what_a_step_of_piflow_counts_for_is_its_error_in_the_velocity(tmp_path, built, monkeypatch):  # noqa: F811
    run = trained(tmp_path, built, 'piflow', monkeypatch)
    step(run)
    for item in run.given_items:
        rows, level = item.rows, item.rows.denoiser.level(item.quantile)
        level = Level(*level[:4])
        target = rows.denoiser.unpack(item.label[1])
        y = torch.randn(rows.shape)

        def velocity(prediction):
            clean, noise = level.split(item.x, prediction)
            return noise - clean
        loss = float(run.loss_fn(rows.denoiser.pack(y), item.label))
        assert loss == pytest.approx(float((velocity(y) - velocity(target)).square().mean()), rel=2e-2)


@every_model
def test_the_state_has_the_noise_the_model_is_told_of(tmp_path, built, monkeypatch):  # noqa: F811
    """Whatever noise levels ordinary training would draw."""
    built[0].model_config.update(timestep_sample_method='logit_normal', sigmoid_scale=2.0, shift=5.0, first_frame_conditioning_p=1.0)
    run = trained(tmp_path, built, 'pfm', monkeypatch)
    step(run)
    for item in run.given_items:
        item.rows.denoiser._levels.clear()
        with sampling_noise_levels(run.model):
            a, b = item.rows.denoiser.level(item.quantile)[:2]
        torch.testing.assert_close(item.x, a * item.rows.clean() + b * item.rows.noise('state'), atol=1e-4, rtol=1e-3)


def sampling_of(name):
    supported = getattr(comfy.supported_models, COMFY[name])
    source = inspect.getsource(supported.get_model)
    base = getattr(comfy.model_base, re.search(r'model_base\.(\w+)\(', source)[1])
    kind = re.search(r'ModelType\.(\w+)', source)
    kind = comfy.model_base.ModelType[kind[1]] if kind else inspect.signature(base.__init__).parameters['model_type'].default
    if name.startswith('sdxl'):
        kind = comfy.model_base.ModelType.V_PREDICTION if name == 'sdxl_v' else comfy.model_base.ModelType.EPS
    return comfy.model_base.model_sampling(types.SimpleNamespace(sampling_settings=supported.sampling_settings, optimizations={}), kind)


def share_of_noise(sampling, sigma):
    """In the state a network of ComfyUI gets at this sigma."""
    one, none = torch.ones(1, 1), torch.zeros(1, 1)
    sigma = torch.tensor([sigma])
    noise, clean = (float(sampling.calculate_input(sigma, sampling.noise_scaling(sigma, *pair))) for pair in ((one, none), (none, one)))
    return noise / (noise + clean)


def check(run, name):
    """The recipe, and whether ComfyUI's 'simple' scheduler gives its noise levels for the model as it is loaded."""
    recipe = run.recipe_for_samplers()
    json.dumps(recipe)
    sampling = sampling_of(name)
    shares, sigmas = recipe['sigmas'], recipe['comfyui_sigmas']
    assert len(shares) == recipe['steps'] == len(sigmas) - 1 and sigmas[-1] == 0
    assert all(b < a for a, b in zip(sigmas, sigmas[1:]))
    assert [share_of_noise(sampling, s) for s in sigmas[:-1]] == pytest.approx(shares, abs=2e-3)
    simple = comfy.samplers.simple_scheduler(sampling, recipe['steps'])
    return recipe, [float(s) for s in simple] == pytest.approx(sigmas, abs=2e-3)


def name_of(request):
    return next(part for part in re.split(r'[\[\]-]', request.node.name) if part in COMFY)


@every_model
@pytest.mark.parametrize('method', METHODS)
def test_comfyui_makes_the_noise_levels_of_the_training(tmp_path, built, method, monkeypatch, request):  # noqa: F811
    run = trained(tmp_path, built, method, monkeypatch)
    name = name_of(request)
    recipe, as_it_is = check(run, name)
    assert as_it_is == (name not in OTHERWISE)
    assert ("scheduler 'simple'" in recipe['how']) == as_it_is and ('ManualSigmas' in recipe['how']) != as_it_is
    if not run.model.turbo_comfyui_scheduler:
        assert next(iter(run.schedules.values())).shares == pytest.approx(recipe['sigmas'], abs=2e-3)
    folder = tmp_path / 'saved'
    folder.mkdir()
    # What the models call the file differs.
    safetensors.torch.save_file({'x': torch.zeros(1)}, folder / 'pytorch_lora_weights.safetensors')
    run.saving({})(folder)
    with safetensors.safe_open(folder / 'pytorch_lora_weights.safetensors', 'pt') as f:
        assert f.metadata()['turbo.how'] == recipe['how'] and 'turbo.curve' not in f.metadata()


@pytest.mark.parametrize('built', [cosmos_predict2], indirect=True, ids=lambda f: f.__name__)
def test_no_two_steps_are_the_same_in_comfyui(tmp_path, built, monkeypatch):  # noqa: F811
    run = trained(tmp_path, built, 'piflow', monkeypatch, steps=8, shift=12.0)
    check(run, 'cosmos_predict2')


@pytest.mark.parametrize('built', [h3_image('p_h3_image', 'PH3ImagePipeline')], indirect=True, ids=['p_h3_image'])
def test_the_node_a_model_needs_is_named(tmp_path, built, monkeypatch):  # noqa: F811
    how = trained(tmp_path, built, 'piflow', monkeypatch).recipe_for_samplers()['how']
    assert 'ManualSigmas' in how and 'ModelSamplingMiniMaxH3 with shift_video 1 and shift_audio 1' in how


@pytest.mark.parametrize('built', [flux], indirect=True, ids=lambda f: f.__name__)
def test_the_guidance_embedding_that_is_bypassed_is_off_in_comfyui_too(tmp_path, built, monkeypatch):  # noqa: F811
    pipe, _ = built
    monkeypatch.setattr(type(pipe), '_is_schnell', False)
    assert pipe.turbo_comfyui_nodes == ''
    pipe.model_config['bypass_guidance_embedding'] = True
    how = trained(tmp_path, built, 'piflow', monkeypatch).recipe_for_samplers()['how']
    assert 'FluxDisableGuidance' in how and 'FluxGuidance' not in how


@pytest.mark.parametrize('built', [wan], indirect=True, ids=lambda f: f.__name__)
@pytest.mark.parametrize('levels, own, split, place, shift', [
    ((0.9, 1), [1, 2], 2, 'first', 5.0), ((0, 0.9), [3, 4], 2, 'second', 5.0),
    # At ComfyUI's own shift, too, no KSampler with all the steps.
    ((0.9, 1), [1, 2], 2, 'first', 8.0)])
def test_the_two_models_of_wan_share_the_steps(tmp_path, built, monkeypatch, levels, own, split, place, shift):  # noqa: F811
    monkeypatch.setattr(type(built[0]), 'rl_trained_levels', lambda self: levels)
    recipe = trained(tmp_path, built, 'dmd', monkeypatch, shift=shift).recipe_for_samplers()
    assert recipe['trained_steps'] == own and len(recipe['sigmas']) == 4
    assert f'takes steps {own[0]} to {own[1]} of the 4: SplitSigmas at step {split}' in recipe['how']
    assert f'this model in the {place}' in recipe['how'] and 'ManualSigmas' in recipe['how']


@pytest.mark.parametrize('built', [ideogram46], indirect=True, ids=lambda f: f.__name__)
def test_a_shift_without_use_does_not_hide_the_node_for_other_sizes(tmp_path, built, monkeypatch):  # noqa: F811
    assert 'Ideogram4Scheduler' in trained(tmp_path, built, 'piflow', monkeypatch, shift=3.0).recipe_for_samplers()['how']


@pytest.mark.parametrize('built', [flux], indirect=True, ids=lambda f: f.__name__)
def test_adapters_that_were_merged_are_part_of_the_base_model(tmp_path, built, monkeypatch):  # noqa: F811
    built[0].model_config['merge_adapters'] = ['/a/style.safetensors', {'path': '/b', 'weight': 0.5}]
    how = trained(tmp_path, built, 'piflow', monkeypatch).recipe_for_samplers()['how']
    assert 'the base model, /a/style.safetensors at strength 1, /b at strength 0.5 with this LoRA at strength 1' in how


@every_model
def test_the_noise_levels_given_are_kept(tmp_path, built, monkeypatch, request, capsys):  # noqa: F811
    if getattr(built[0], 'output_heads', 1) > 1:
        pytest.skip('its grid is a part of the weights')
    run = trained(tmp_path, built, 'piflow', monkeypatch, sigmas=[0.98, 0.7, 0.3])
    recipe, _ = check(run, name_of(request))
    # The most noise of SDXL leaves some of the picture.
    first = 0.936 if 'sdxl' in request.node.name else 0.98
    assert recipe['sigmas'] == pytest.approx([first, 0.7, 0.3], abs=1e-3) and recipe['steps'] == 3
    assert 'ManualSigmas with ' in recipe['how']
    assert ('The nearest are used' in capsys.readouterr().out) == (first < 0.98)
