"""The preview sampler (utils/preview.py) on every model's own prepare_inputs: the noise levels it reads off them, the
layers' inputs it builds, the way back from a prediction, and the whole loop with a network that is always right."""

import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from utils import preview
from utils.preview import Denoiser, Sample, denoise, flow_sigmas, sampling_noise_levels

IMAGE = (1, 16, 6, 8)
VIDEO = (1, 16, 3, 6, 8)
STILL = (1, 16, 1, 6, 8)
TEXT = [torch.randn(5, 12)]
MASK = [torch.ones(5, dtype=torch.long)]


def bare(cls, model_config=None, **attributes):
    pipe = cls.__new__(cls)
    pipe.config = {'model': model_config if model_config is not None else {}}
    pipe.model_config = pipe.config['model']
    # Some pipelines look up in it what they do not have themselves.
    pipe.diffusers_pipeline = SimpleNamespace()
    for name, value in attributes.items():
        setattr(pipe, name, value)
    return pipe


def flux():
    from models.flux import FluxPipeline as cls
    transformer = SimpleNamespace(time_text_embed=SimpleNamespace(guidance_embedder=None))
    pipe = bare(cls, {'guidance': 1.0, 'shift': 3.0}, is_flex2=False, transformer=transformer)
    pipe._prepare_latent_image_ids = lambda bs, h, w, device, dtype: torch.zeros(h * w, 3)
    return pipe, IMAGE, {'clip_embed': torch.zeros(1, 4), 't5_embed': torch.zeros(1, 5, 12)}


def flux_control():
    pipe, shape, batch = flux()
    return pipe, shape, {**batch, 'control_latents': torch.randn(shape)}


def chroma():
    from models.chroma import ChromaPipeline as cls
    pipe = bare(cls, {'flux_shift': True})
    pipe._prepare_latent_image_ids = lambda bs, h, w, device, dtype: torch.zeros(h * w, 3)
    return pipe, IMAGE, {'t5_embed': torch.zeros(1, 5, 12), 't5_attention_mask': torch.ones(1, 5)}


def lumina_2():
    from models.lumina_2 import Lumina2Pipeline as cls
    return (bare(cls, {'lumina_shift': True, 'sigmoid_scale': 1.3}), IMAGE,
            {'prompt_embeds': torch.zeros(1, 5, 12), 'prompt_masks': torch.ones(1, 5)})


def omnigen2():
    from models.omnigen2 import OmniGen2Pipeline as cls
    return bare(cls), IMAGE, {'prompt_embeds': torch.zeros(1, 5, 12), 'prompt_attention_mask': torch.ones(1, 5)}


def sd3():
    from models.sd3 import SD3Pipeline as cls
    return bare(cls), IMAGE, {'prompt_embed': torch.zeros(1, 5, 4), 'pooled_prompt_embed': torch.zeros(1, 6),
                              'prompt_2_embed': torch.zeros(1, 5, 4), 'pooled_prompt_2_embed': torch.zeros(1, 6),
                              't5_prompt_embed': torch.zeros(1, 5, 12)}


def auraflow():
    from models.auraflow import AuraFlowPipeline as cls
    return bare(cls), IMAGE, {'prompt_embeds': torch.zeros(1, 5, 12)}


def hidream():
    from einops import rearrange
    from models.hidream import HiDreamPipeline as cls

    def patchify(x, max_seq):
        return rearrange(x, 'b c (h p) (w q) -> b (h w) (p q c)', p=2, q=2), None, [[x.shape[-2] // 2, x.shape[-1] // 2]]

    def tokenizer(caption, **kwargs):
        return SimpleNamespace(input_ids=torch.zeros(1, 4, dtype=torch.long), attention_mask=torch.ones(1, 4))
    tokenizer.model_max_length = 128
    pipe = bare(cls)
    pipe.diffusers_pipeline.tokenizer_4 = tokenizer
    pipe.transformer = SimpleNamespace(patchify=patchify, max_seq=64)
    return pipe, IMAGE, {'pooled_prompt_embeds_1': torch.zeros(1, 4), 'pooled_prompt_embeds_2': torch.zeros(1, 4),
                         't5_prompt_embeds': torch.zeros(1, 5, 12)}


def hunyuan_image():
    from models.hunyuan_image import HunyuanImagePipeline as cls
    return bare(cls), IMAGE, {'text_emb': TEXT, 'byt5_emb': TEXT}


def qwen_image():
    from models.qwen_image import QwenImagePipeline as cls
    pipe = bare(cls, transformer=SimpleNamespace(config=SimpleNamespace(in_channels=64)))
    pipe._pack_latents = lambda x, bs, c, h, w: x.view(bs, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(bs, h * w // 4, 4 * c)
    return pipe, STILL, {'prompt_embeds': TEXT}


def qwen_image_control():
    pipe, shape, batch = qwen_image()
    return pipe, shape, {**batch, 'control_latents': torch.randn(shape)}


def cosmos(monkeypatch):
    if 'models.cosmos' not in sys.modules:
        # Loads peft and the VAEs of diffusers first: accelerate looks for the real transformer_engine there.
        import models.wan.wan  # noqa: F401
        from diffusers import AutoencoderKL  # noqa: F401
        for name in ('', '.pytorch', '.pytorch.attention'):
            monkeypatch.setitem(sys.modules, f'transformer_engine{name}', MagicMock(__spec__=ModuleSpec('transformer_engine', None)))
    from models.cosmos import CosmosPipeline as cls

    def scaling(sigma):
        return 0.25 / (sigma ** 2 + 0.25), 0.5 * sigma / (sigma ** 2 + 0.25).sqrt(), 1 / (sigma ** 2 + 0.25).sqrt(), sigma.log() / 4
    return bare(cls, model=SimpleNamespace(scaling=scaling)), VIDEO, {'prompt_embeds': torch.zeros(1, 5, 12)}


def cosmos_predict2():
    from models.cosmos_predict2 import CosmosPredict2Pipeline as cls
    pipe = bare(cls, {'min_t': 0.2}, cache_text_embeddings=True, use_context_refiner=True, teacher=None)
    return pipe, STILL, {'prompt_embeds': torch.zeros(1, 5, 12), 'attn_mask': torch.ones(1, 5)}


def ltx_video():
    from models.ltx_video import LTXVideoPipeline as cls

    def prepare_conditioning(conditioning_items, init_latents, **kwargs):
        packed = init_latents.flatten(2).transpose(1, 2)
        return packed, torch.zeros(1, 3, packed.shape[1]), None, 0
    pipe = bare(cls, {'first_frame_conditioning_p': 1.0},
                vae=SimpleNamespace(temporal_downscale_factor=8, spatial_downscale_factor=32))
    pipe.prepare_conditioning = prepare_conditioning
    return pipe, VIDEO, {'prompt_embeds': torch.zeros(1, 5, 12), 'prompt_attention_mask': torch.ones(1, 5)}


def hunyuan_video(monkeypatch):
    from models import hunyuan_video as module
    monkeypatch.setattr(module, 'get_rotary_pos_embed', lambda *args: (torch.zeros(4, 2), torch.zeros(4, 2)))
    return (bare(module.HunyuanVideoPipeline, transformer=None), VIDEO,
            {'prompt_embeds_1': torch.zeros(1, 5, 12), 'prompt_attention_mask_1': torch.ones(1, 5), 'prompt_embeds_2': torch.zeros(1, 12)})


def wan():
    from models.wan.wan import WanPipeline as cls
    # As the 2.2 high-noise expert trains: the previews still use the whole range.
    pipe = bare(cls, {'min_t': 0.875, 'shift': 5.0}, model_type='i2v', cache_text_embeddings=True,
                t_dist=torch.sigmoid(torch.randn(1000).sort().values))
    return pipe, VIDEO, {'y': torch.randn(VIDEO), 'clip_context': torch.randn(1, 4, 12), 'text_embeddings': torch.zeros(1, 5, 12),
                         'seq_lens': torch.tensor([5])}


def sdxl(v_pred=False):
    from diffusers import DDPMScheduler
    from models.sdxl import SDXLPipeline as cls
    scheduler = DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear', num_train_timesteps=1000)
    pipe = bare(cls)
    # Properties of the pipeline, which read its diffusers pipeline.
    pipe.diffusers_pipeline = SimpleNamespace(
        scheduler=scheduler, tokenizer=None, tokenizer_2=None, vae_scale_factor=8,
        text_encoder_2=SimpleNamespace(config=SimpleNamespace(projection_dim=8)),
        _get_add_time_ids=lambda *args, **kwargs: torch.zeros(1, 6))
    pipe.scheduler, pipe.v_pred = scheduler, v_pred
    pipe._get_input_ids = lambda caption, tokenizer: torch.zeros(1, 7, dtype=torch.long)
    pipe._get_add_time_ids = lambda *args, **kwargs: torch.zeros(1, 6)
    return pipe, (1, 4, 6, 8), {}


def sdxl_v():
    return sdxl(v_pred=True)


def comfy(module, cls, shape, model_config=None, **attributes):
    def build():
        import importlib
        pipe = bare(getattr(importlib.import_module(f'models.{module}'), cls), model_config, dtype=torch.float32, **attributes)
        return pipe, shape, {'text_embeds_0': TEXT, 'attention_mask_0': MASK}
    build.__name__ = module
    return build


flux2_dev = comfy('flux2', 'Flux2Pipeline', IMAGE, is_32b=True)
flux2_dev.__name__ = 'flux2_dev'


def hunyuan_video_15():
    from models.hunyuan_video_15 import HunyuanVideo15Pipeline as cls
    return bare(cls), VIDEO, {'text_embeds': TEXT, 'attention_mask': MASK, 'byt5_embeds': TEXT, 'byt5_attention_mask': MASK}


def minimax_h3():
    from models.minimax_h3 import MinimaxH3Pipeline as cls
    pipe = bare(cls, diffusion_model=SimpleNamespace(sigma_shift_video=12.0, sigma_shift_audio=3.0), cfg=1, is_video_vae=True)
    pipe.get_conds = lambda inputs: ()
    return pipe, VIDEO, {'audio_latents': [None]}


def h3_image(module, cls):
    def build():
        import importlib
        pipe = bare(getattr(importlib.import_module(f'models.{module}'), cls), {'timestep_sample_method': 'pdd_grid', 'shift': 3.0})
        pipe.get_conds = lambda inputs: (torch.zeros(1, 5, 12), torch.ones(1, 5), torch.ones(1, 5))
        pipe.diffusion_model = SimpleNamespace(pdd_sigmas=[1.0, 0.9, 0.7, 0.4, 0.2, 0.1, 0.0])
        return pipe, STILL, {}
    build.__name__ = module
    return build


def ideogram46():
    from models.ideogram46 import Ideogram46Pipeline as cls
    pipe = bare(cls, {'timestep_sample_method': 'ideogram46'}, spatial_compression=16)
    pipe.get_conds = lambda inputs: ()
    return pipe, IMAGE, {}


def moss():
    from models import moss_image as module
    pipe = bare(module.MossImagePipeline, noise_sampler=module.NoiseLevelSampler('logit_normal', -1.09, 1.0, 1.0, 0.1, 1.0, 0.1, 0.9),
                distill=None, diffusion_model=SimpleNamespace(layers=[None] * 32), layer_state=SimpleNamespace(reference_cache=None), dtype=torch.float32)
    pipe.get_conds = lambda inputs: (torch.zeros(1, 5, 12), torch.ones(1, 5))
    return pipe, IMAGE, {'prompt_embeds': TEXT}


FLOW = [flux, flux_control, chroma, lumina_2, omnigen2, sd3, auraflow, hidream, hunyuan_image, qwen_image, qwen_image_control, cosmos_predict2,
        ltx_video, hunyuan_video, wan, hunyuan_video_15, minimax_h3, ideogram46, moss,
        h3_image('minimax_h3_image', 'MiniMaxH3ImagePipeline'), h3_image('p_h3_image', 'PH3ImagePipeline'),
        comfy('z_image', 'ZImagePipeline', IMAGE, {'shift': 2.0, 'max_t': 0.5}), comfy('krea2', 'Krea2Pipeline', STILL),
        comfy('ernie_image', 'ErnieImagePipeline', IMAGE), comfy('flux2', 'Flux2Pipeline', IMAGE, is_32b=False), flux2_dev,
        comfy('qwen_image21', 'QwenImage21Pipeline', IMAGE), comfy('ltx2', 'LTX2Pipeline', VIDEO)]
OTHERS = [cosmos, sdxl, sdxl_v]


@pytest.fixture
def importable(monkeypatch):
    """wan, cosmos, lumina_2 and hunyuan_image import what only a GPU machine has."""
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    if 'pynvml' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'pynvml', MagicMock())
    # Its imports load transformers a second time: what is set on the first one is lost.
    import models.base  # noqa: F401
    import transformers
    if not hasattr(transformers, 'AutoModelForVision2Seq'):
        monkeypatch.setattr(transformers, 'AutoModelForVision2Seq', None, raising=False)
    # These two run without flash-attn, and look for it once, at their import.
    import models.hunyuan_video  # noqa: F401
    import models.wan.wan  # noqa: F401
    loaded = set(sys.modules)
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'fake_flash_attn'))
    yield
    # The tests of other files find them as this machine has them.
    for name in set(sys.modules) - loaded:
        if name.split('.')[0] in ('flash_attn', 'flash_attn_interface', 'cosmos1') or name in ('models.lumina_2', 'models.hidream', 'models.hunyuan_image', 'models.cosmos'):
            del sys.modules[name]


@pytest.fixture
def built(request, monkeypatch, importable):
    build = request.param
    pipe, shape, batch = build(monkeypatch) if build in (hunyuan_video, cosmos) else build()
    batch = {'latents': torch.zeros(shape), 'mask': None, 'caption': ['a cat'], **batch}
    settings = {'width': 128, 'height': 96, 'frames': 1, 'seed': 3, **pipe.preview_settings(False), 'steps': 7, 'cfg': 1.0}
    sample = Sample('a cat', settings=settings, batches={'cond': batch, 'uncond': batch})
    preview._drop_unused(pipe, sample)
    return pipe, sample


every_model = pytest.mark.parametrize('built', FLOW + OTHERS, indirect=True, ids=lambda f: f.__name__)


@pytest.mark.parametrize('built', FLOW, indirect=True, ids=lambda f: f.__name__)
@pytest.mark.parametrize('sigma', [1.0, 0.8, 0.31])
def test_the_noise_level_of_a_flow_model_is_the_one_asked_for(built, sigma):
    """Whatever shift, method, min_t and max_t the run trains with."""
    pipe, sample = built
    before = dict(pipe.model_config)
    with sampling_noise_levels(pipe), torch.no_grad():
        a, b, c, d = Denoiser(pipe, sample.batches).level(pipe.preview_quantile(sigma))
    assert b == pytest.approx(sigma, abs=2e-4) and a == pytest.approx(1 - sigma, abs=2e-4)
    assert (c, d) in ((-1.0, 1.0), (1.0, -1.0)) or (abs(c) == pytest.approx(1, abs=1e-5) and c == pytest.approx(-d))
    assert pipe.model_config == before


@every_model
def test_the_layers_get_the_state_as_a_training_input(built):
    """The features of the state a x0 + b n are those of a training batch with the latents x0 and the noise n."""
    pipe, sample = built
    with sampling_noise_levels(pipe), torch.no_grad():
        denoiser = Denoiser(pipe, sample.batches)
        x0, n = torch.randn(denoiser.like.shape), torch.randn(denoiser.like.shape)
        a, b, _, _ = denoiser.level(0.6)
        got = denoiser.features(a * x0 + b * n, 0.6, 'cond')
        # prepare_inputs is linear in the latents and the noise, and some models pack them before they draw the noise.
        clean = pipe.preview_noisy_input(denoiser._prepare(x0, 0.0, 0.0, 0.6)[0])
        both = pipe.preview_noisy_input(denoiser._prepare(n, 1.0, 0.0, 0.6)[0])
        target = pipe.preview_noisy_input(denoiser._prepare(torch.zeros_like(x0), 0.0, 0.0, 0.6)[0])
    noisy = pipe.preview_noisy_input(got)
    expected = (clean - target) + (both - target) * b / (a + b) + target
    torch.testing.assert_close(noisy, expected, atol=1e-5, rtol=1e-4)
    assert all(torch.is_tensor(f) for f in got)


def right_network(denoiser, x0, asked):
    """run() of a network that knows the clean latents: the training target of (x0, the noise that is in the state)."""
    features = denoiser.features

    def remember(x, quantile, branch):
        asked.append((x, quantile, branch))
        return features(x, quantile, branch)
    denoiser.features = remember

    def run(inputs, branch, step):
        x, quantile, _ = asked[-1]
        a, b, c, d = denoiser.level(quantile)
        n = (x - a * x0) / b
        denoiser.unpack(torch.zeros_like(denoiser._prepare(x0, 0.0, 0.0, 0.5)[1][0]))
        sign = 0.0 if denoiser._scale == c else (denoiser._scale - denoiser.level(0.5)[2]) / denoiser.level(0.5)[3]
        return denoiser._prepare((c * x0 + d * n) / denoiser._scale, sign, 0.0, 0.5)[1][0]
    return run


@every_model
def test_sampling_with_a_network_that_is_right_gives_the_clean_latents(built, monkeypatch):
    pipe, sample = built
    if getattr(pipe, 'output_heads', None):
        pipe.output_heads = 6
    made = []

    class Recorded(Denoiser):
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)
    monkeypatch.setattr(preview, 'Denoiser', Recorded)
    asked = []
    x0 = torch.randn(sample.batches['cond']['latents'].shape)
    network = []

    def run(features, branch, step):
        if not network:
            network.append(right_network(made[0], x0, asked))
            # The first state was asked for before this network was there: it is the noise at the first level.
            quantile = pipe.preview_quantile(pipe.preview_sigmas(sample)[0])
            b = made[0].level(quantile)[1]
            asked.append((b * torch.randn(x0.shape, generator=torch.Generator().manual_seed(3)), quantile, 'cond'))
        return network[0](features, branch, step)

    with sampling_noise_levels(pipe), torch.no_grad():
        result = denoise(pipe, sample, run)
    assert len(asked) == len(pipe.preview_sigmas(sample))
    torch.testing.assert_close(result, x0, atol=2e-3, rtol=2e-3)


@every_model
def test_the_start_up_probe_accepts_the_model(built):
    pipe, sample = built
    with sampling_noise_levels(pipe), torch.no_grad():
        pipe.preview_probe(sample)


def test_what_prepare_inputs_draws_besides_the_noise_is_the_same_each_time():
    drawn = []
    for _ in range(2):
        with preview._noise(0.0, 1.0, 1):
            drawn.append(torch.rand(3))
    assert torch.equal(*drawn)


def test_what_prepare_inputs_draws_besides_the_noise_is_the_same_for_every_row():
    """The sound of a still image of P-H3-Image. Tensors of another first dimension, and random numbers outside, are left."""
    def drawn(rows):
        with preview._noise(0.0, 1.0, rows):
            return torch.randn((rows, 4, 5), device='cpu'), torch.randn(7, 4)
    (one, other), (three, unlike) = drawn(1), drawn(3)
    assert all(torch.equal(row, one[0]) for row in three) and three.shape == (3, 4, 5)
    assert other.shape == unlike.shape == (7, 4) and not torch.equal(unlike[0], unlike[1])
    torch.manual_seed(0)
    assert not torch.equal(*torch.randn(2, 3))


@pytest.mark.parametrize('built', [chroma], indirect=True, ids=['chroma'])
def test_a_target_that_is_not_a_rearrangement_of_the_latents_is_refused(built, monkeypatch):
    pipe, sample = built
    prepare = pipe.prepare_inputs

    def weighted(*args, **kwargs):
        features, (target, *rest) = prepare(*args, **kwargs)
        weight = torch.ones(target.shape)
        weight[..., 1:] = 2
        return features, (target * weight, *rest)
    monkeypatch.setattr(pipe, 'prepare_inputs', weighted)
    with sampling_noise_levels(pipe), torch.no_grad(), pytest.raises(preview.Unsupported, match='not a rearrangement'):
        pipe.preview_probe(sample)


@pytest.mark.parametrize('is_32b', [True, False])
def test_flux2_dev_has_embedded_guidance_and_klein_none(is_32b, importable):
    pipe, shape, batch = comfy('flux2', 'Flux2Pipeline', IMAGE, is_32b=is_32b)()
    settings = pipe.preview_settings(False)
    assert (settings['cfg'], settings.get('guidance')) == ((1.0, 4.0) if is_32b else (4.0, None))
    assert pipe.preview_unused == (() if is_32b else ('guidance',))
    previews = preview.Previews.__new__(preview.Previews)
    previews.model = pipe
    batch = {**batch, 'latents': torch.zeros(shape)}
    # Training is at guidance 1, whatever [model] guidance says.
    pipe.model_config['guidance'] = 7.0
    assert pipe.get_conds(batch)[1].tolist() == [1.0]
    with previews._guidance(Sample('a cat', settings=settings)):
        assert pipe.get_conds(batch)[1].tolist() == [4.0 if is_32b else 1.0]
    assert pipe.get_conds(batch)[1].tolist() == [1.0]


def test_ideogram4_has_the_schedule_of_its_comfyui_node():
    from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler
    from models.ideogram4 import Ideogram4Pipeline
    pipe = bare(Ideogram4Pipeline, {})
    steps = pipe.preview_settings(False)['steps']
    got = pipe.preview_sigmas({'steps': steps, 'width': 1344, 'height': 768})
    node = Ideogram4Scheduler.execute(20, 1344, 768, 0.0, 1.75, 0.5).args[0]
    assert len(got) == 20 and got == pytest.approx(node[:-1].tolist())


def test_minimax_h3_guidance_is_put_back_against_the_empty_caption_it_was_taken_out_with():
    from models.minimax_h3 import MinimaxH3Pipeline
    assert 'negative_prompt' in bare(MinimaxH3Pipeline, {}, cfg=3.0).preview_unused
    assert 'negative_prompt' not in bare(MinimaxH3Pipeline, {}, cfg=1.0).preview_unused


@pytest.mark.parametrize('model_type, folder, model_config, shift, cfg', [
    ('t2v', 'Wan2.1-T2V-14B', {}, 8.0, 5.0), ('t2v', 'low_noise_model', {'max_t': 0.875}, 12.0, 3.0),
    ('t2v', 'high_noise_model', {'min_t': 0.875}, 12.0, 4.0), ('t2v', 'low_noise_model', {'min_t': 0.875}, 12.0, 4.0),
    ('ti2v', 'Wan2.2-TI2V-5B', {}, 5.0, 5.0), ('i2v', 'Wan2.1-I2V', {}, 5.0, 5.0), ('i2v_v2', 'low_noise_model', {}, 5.0, 3.5)])
def test_wan_previews_have_the_settings_of_the_release(model_type, folder, model_config, shift, cfg, importable):
    from models.wan.wan import WanPipeline as cls
    pipe = bare(cls, model_config, model_type=model_type, original_model_config_path=Path('/models') / folder / 'config.json')
    settings = pipe.preview_settings(False)
    assert (settings['shift'], settings['cfg']) == (shift, cfg)


@pytest.mark.parametrize('built', [chroma], indirect=True, ids=['chroma'])
def test_a_schedule_that_does_not_fall_is_refused(built, monkeypatch):
    pipe, sample = built
    monkeypatch.setattr(pipe, 'preview_sigmas', lambda sample: [1.0, 0.4, 0.4])
    with sampling_noise_levels(pipe), torch.no_grad(), pytest.raises(preview.Unsupported, match='do not fall'):
        denoise(pipe, sample, None)


def test_flow_sigmas_are_the_shifted_schedule():
    assert flow_sigmas(4, 1.0) == [1.0, 0.75, 0.5, 0.25]
    assert flow_sigmas(2, 3.0) == [1.0, 0.75]
