"""The ComfyUI nodes of tools/comfyui_turbo_gmflow on small versions of ComfyUI's own networks, through its samplers."""

import copy
import importlib
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.model_patcher
import comfy.model_prefetch
import comfy.ops
import comfy.sample
import comfy.samplers
import comfy.supported_models
import pytest
import safetensors.torch
import torch

from models.moss_image import NoiseLevelSampler
from test import test_comfy_equivalence as tiny
from test.test_comfy_equivalence import pytorch_attention, randomize  # noqa: F401
from test.test_preview_models import importable  # noqa: F401
from test.test_rl_models import loaded, text
from tools.comfyui_turbo_gmflow import gmflow, nodes
from utils.turbo import mixture
from utils.turbo.schedule import Schedule, sample_for

KIND = comfy.model_base.ModelType
OPS = {'dtype': torch.float32, 'operations': comfy.ops.manual_cast}
WIDTH = 24
FLUX_LIKE = dict(vec_in_dim=16, context_in_dim=WIDTH, hidden_size=64, mlp_ratio=2.0, num_heads=2, depth=1, depth_single_blocks=1,
                 axes_dim=[8, 12, 12], theta=100, qkv_bias=True)


def flux():
    from comfy.ldm.flux.model import Flux
    return Flux(in_channels=16, out_channels=16, patch_size=2, guidance_embed=True, txt_ids_dims=[], **FLUX_LIKE, **OPS)


def chroma():
    from comfy.ldm.chroma.model import Chroma
    return Chroma(in_channels=64, out_channels=64, patch_size=2, in_dim=64, out_dim=64, hidden_dim=32, n_layers=1,
                  txt_ids_dims=[], **FLUX_LIKE, **OPS)


def sd3():
    from comfy.ldm.modules.diffusionmodules.mmdit import OpenAISignatureMMDITWrapper
    network = OpenAISignatureMMDITWrapper(
        input_size=None, patch_size=2, in_channels=16, depth=2, adm_in_channels=16, pos_embed_max_size=16, num_patches=256,
        context_embedder_config={'target': 'torch.nn.Linear', 'params': {'in_features': WIDTH, 'out_features': 128}}, **OPS)
    # Memory as it was found until a checkpoint is loaded.
    torch.nn.init.normal_(network.pos_embed, std=0.02)
    return network


def auraflow():
    from comfy.ldm.aura.mmdit import MMDiT
    return MMDiT(in_channels=4, out_channels=4, dim=64, n_layers=2, n_double_layers=1, n_heads=2, global_conddim=64,
                 cond_seq_dim=WIDTH, max_seq=64, **OPS)


def hidream():
    from comfy.ldm.hidream.model import HiDreamImageTransformer2DModel
    return HiDreamImageTransformer2DModel(
        patch_size=2, in_channels=16, out_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=32,
        num_attention_heads=2, caption_channels=[WIDTH, WIDTH], text_emb_dim=16, num_routed_experts=2, num_activated_experts=1,
        axes_dims_rope=(8, 12, 12), max_resolution=(16, 16), llama_layers=[0, 0], **OPS)


def lumina():
    from comfy.ldm.lumina.model import NextDiT
    return NextDiT(patch_size=2, in_channels=16, dim=96, n_layers=1, n_refiner_layers=1, n_heads=2, n_kv_heads=2, multiple_of=16,
                   qk_norm=True, cap_feat_dim=WIDTH, axes_dims=(16, 16, 16), axes_lens=(64, 64, 64), **OPS)


def omnigen2():
    from comfy.ldm.omnigen.omnigen2 import OmniGen2Transformer2DModel
    return OmniGen2Transformer2DModel(hidden_size=96, num_layers=1, num_refiner_layers=1, num_attention_heads=2, num_kv_heads=1,
                                      axes_dim_rope=(16, 16, 16), axes_lens=(64, 64, 64), text_feat_dim=WIDTH, **OPS)


def qwen_image():
    from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel
    return QwenImageTransformer2DModel(num_layers=1, attention_head_dim=32, num_attention_heads=2, joint_attention_dim=WIDTH,
                                       axes_dims_rope=(8, 12, 12), **OPS)


def hunyuan(patch, channels):
    from comfy.ldm.hunyuan_video.model import HunyuanVideo
    axes = [8, 12, 12] if len(patch) == 3 else [16, 16]
    return HunyuanVideo(in_channels=channels, out_channels=channels, patch_size=patch, guidance_embed=False, byt5=False,
                        meanflow=False, use_cond_type_embedding=False, vision_in_dim=None, meanflow_sum=False,
                        **{**FLUX_LIKE, 'vec_in_dim': None, 'axes_dim': axes}, **OPS)


def ltx():
    from comfy.ldm.lightricks.model import LTXVModel
    return LTXVModel(in_channels=128, cross_attention_dim=64, attention_head_dim=32, num_attention_heads=2, caption_channels=WIDTH,
                     num_layers=1, **OPS)


def wan():
    from comfy.ldm.wan.model import WanModel
    return WanModel(dim=96, ffn_dim=64, freq_dim=32, text_dim=WIDTH, num_heads=2, num_layers=1, **OPS)


def cosmos_predict2():
    from comfy.ldm.cosmos.predict2 import MiniTrainDIT
    return MiniTrainDIT(max_img_h=16, max_img_w=16, max_frames=4, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
                        model_channels=64, num_blocks=1, num_heads=2, crossattn_emb_channels=WIDTH, pos_emb_cls='rope3d',
                        use_adaln_lora=True, adaln_lora_dim=16, **OPS)


def sdxl():
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
    return UNetModel(image_size=32, in_channels=4, out_channels=4, model_channels=32, num_res_blocks=1, channel_mult=(1, 2),
                     num_classes='sequential', adm_in_channels=16, num_head_channels=32, use_spatial_transformer=True,
                     transformer_depth=[0, 1], transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1, context_dim=WIDTH,
                     use_linear_in_transformer=True, **OPS)


VECTOR = {'y': torch.randn(1, 16)}
STILL = (1, 16, 8, 12)
CLIP = (1, 16, 3, 8, 12)
NETWORKS = {
    'flux': (flux, 'flux.FluxPipeline', KIND.FLUX, STILL, {**VECTOR, 'guidance': torch.tensor([3.5])}),
    'chroma': (chroma, 'chroma.ChromaPipeline', KIND.FLUX, STILL, {'guidance': torch.tensor([0.0])}),
    'sd3': (sd3, 'sd3.SD3Pipeline', KIND.FLOW, STILL, VECTOR),
    'auraflow': (auraflow, 'auraflow.AuraFlowPipeline', KIND.FLOW, (1, 4, 8, 12), {}),
    'hidream': (hidream, 'hidream.HiDreamPipeline', KIND.FLOW, STILL, {**VECTOR, 'encoder_hidden_states_llama3': torch.randn(1, 2, 7, WIDTH)}),
    'lumina_2': (lumina, 'lumina_2.Lumina2Pipeline', KIND.FLOW, STILL, {'num_tokens': 7}),
    'omnigen2': (omnigen2, 'omnigen2.OmniGen2Pipeline', KIND.FLOW, STILL, {'num_tokens': 7}),
    'qwen_image': (qwen_image, 'qwen_image.QwenImagePipeline', KIND.FLUX, (1, 16, 1, 8, 12), {}),
    'hunyuan_image': (lambda: hunyuan([1, 1], 64), 'hunyuan_image.HunyuanImagePipeline', KIND.FLOW, (1, 64, 8, 12), {}),
    'hunyuan_video': (lambda: hunyuan([1, 2, 2], 16), 'hunyuan_video.HunyuanVideoPipeline', KIND.FLOW, CLIP, {}),
    'ltx_video': (ltx, 'ltx_video.LTXVideoPipeline', KIND.FLUX, (1, 128, 3, 4, 6), {'attention_mask': torch.ones(1, 7)}),
    'wan': (wan, 'wan.wan.WanPipeline', KIND.FLOW, CLIP, {}),
    'cosmos_predict2': (cosmos_predict2, 'cosmos_predict2.CosmosPredict2Pipeline', KIND.FLOW, CLIP, {}),
    'sdxl': (sdxl, 'sdxl.SDXLPipeline', KIND.EPS, (1, 4, 8, 12), VECTOR),
    'sdxl_v': (sdxl, 'sdxl.SDXLPipeline', KIND.V_PREDICTION, (1, 4, 8, 12), VECTOR),
}


def patcher(network, kind, conditions, **sampling):
    """A ComfyUI MODEL of a network, which gives it `conditions` beside the text."""
    class Model(comfy.model_base.BaseModel):
        def extra_conds(self, **kwargs):
            found = {'c_crossattn': comfy.conds.CONDRegular(kwargs['cross_attn'])}
            return found | {key: comfy.conds.CONDRegular(value) if torch.is_tensor(value) else comfy.conds.CONDConstant(value)
                            for key, value in conditions.items()}
    config = types.SimpleNamespace(
        unet_config={'disable_unet_model_creation': True}, latent_format=comfy.latent_formats.LatentFormat(), manual_cast_dtype=None,
        sampling_settings=sampling or {'shift': 3.0}, memory_usage_factor=1.0, optimizations={}, custom_operations=None)
    model = Model(config, kind)
    network.dtype = torch.float32
    model.diffusion_model = network.eval().requires_grad_(False)
    return comfy.model_patcher.ModelPatcher(model, torch.device('cpu'), torch.device('cpu'))


def settings_of(pipe, components, steps, shares, shift, **more):
    return {'components': components, 'policy_substeps': 16, 'final_step_scale': 0.5, 'steps': steps, 'shares': shares, 'shift': shift,
            'head_comfy': pipe.turbo_head_comfy or pipe.turbo_head, 'pixels': pipe.turbo_head_pixels,
            'pixels_first': pipe.turbo_head_pixels_first, 'fold': pipe.turbo_head_unfold, **more}


def new_head(network, settings, noise):
    path, modulation = settings['head_comfy']
    head = gmflow.MixtureHead(gmflow.resolve(network, path), settings['components'], settings['pixels'],
                              gmflow.resolve(network, modulation) if modulation else None, settings['pixels_first'])
    head.spread(noise, torch.Generator().manual_seed(1))
    if modulation:
        gmflow.resolve(network, modulation)._forward_pre_hooks.clear()
    return head


@pytest.fixture
def load(tmp_path, monkeypatch):
    """The node, with a file of these tensors as its choice."""
    def loaded_node(model, head, settings, steps=0, shift=0.0, temperature=-1.0):
        path = tmp_path / 'turbo_head.safetensors'
        safetensors.torch.save_file({key: value.detach().contiguous() for key, value in head.tensors().items()}, path,
                                    metadata={'turbo': json.dumps(settings)})
        monkeypatch.setattr(nodes.folder_paths, 'get_full_path_or_raise', lambda kind, name: str(path), raising=False)
        return nodes.TurboGMFlow().load(model, path.name, steps, shift, temperature)
    return loaded_node


def sampled(model, sampler, sigmas, noise, context):
    condition = [[context, {}]]
    return comfy.sample.sample_custom(model, noise, 1.0, sampler, sigmas, condition, condition, torch.zeros_like(noise),
                                      disable_pbar=True, seed=0)


def of_class(cls):
    """What a model says about its output layer, without its weights."""
    pipe = cls.__new__(cls)
    pipe.model_config = {}
    return pipe


@pytest.fixture(params=NETWORKS)
def case(request, importable):  # noqa: F811
    make, path, kind, shape, conditions = NETWORKS[request.param]
    module, name = path.rsplit('.', 1)
    cls = of_class(getattr(importlib.import_module(f'models.{module}'), name))
    torch.manual_seed(0)
    network = randomize(make())
    return network, cls, patcher(network, kind, conditions), shape, conditions


def test_the_channels_are_for_the_pixels_the_model_says(case):
    network, cls, model, shape, conditions = case
    settings = settings_of(cls, 2, 4, None, 3.0)
    head = new_head(network, settings, 0.05)
    head.mode = 'channels'
    gmflow.put_in_place(network, settings['head_comfy'][0], head)
    out = network(torch.randn(shape), torch.tensor([0.5]), context=torch.randn(1, 7, WIDTH), **conditions)
    channels = gmflow.unfolded(out.abs().round().long() - 1, cls.turbo_head_unfold)
    assert torch.equal(gmflow.pixel_groups(channels, head.width), head.groups)


@pytest.mark.parametrize('spread', [False, True])
def test_one_narrow_component_takes_the_steps_of_euler(case, load, spread):
    """All components alike and without a width: the policy's way through a step is straight."""
    network, cls, model, shape, conditions = case
    shares = [0.97, 0.8, 0.5, 0.2]
    settings = settings_of(cls, 3, 4, shares, 3.0)
    head = new_head(network, settings, 0.3 if spread else 0.0)
    with torch.no_grad():
        head.layers.logstds[-1].weight.zero_()
        head.layers.logstds[-1].bias.fill_(-1.0 if spread else -12.0)
    patched, sampler, sigmas = load(model, head, settings)
    flow = model.model.model_type in (KIND.FLUX, KIND.FLOW)
    expected = [*(s if flow else s / (1 - s) for s in shares), 0]
    assert sigmas.tolist() == pytest.approx(expected)
    noise, context = torch.randn(shape), torch.randn(1, 7, WIDTH)
    before = {key: value.clone() for key, value in network.state_dict().items()}
    ours = sampled(patched, sampler, sigmas, noise, context)
    euler = sampled(model, comfy.samplers.sampler_object('euler'), sigmas, noise, context)
    distance = (ours - euler).abs().max() / euler.abs().max()
    assert distance > 1e-2 if spread else distance < 2e-3
    # The model given to the node is as it was, and what ComfyUI keeps of it too.
    assert network.state_dict().keys() == before.keys()
    assert all(torch.equal(value, before[key]) for key, value in network.state_dict().items())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in network.modules())
    assert not patched.object_patches and not patched.object_patches_backup
    assert torch.equal(sampled(model, comfy.samplers.sampler_object('euler'), sigmas, noise, context), euler)


def test_a_part_of_the_steps_is_cooled_like_the_whole(small, load, monkeypatch):
    """Two samplers in a row, as with SplitSigmas for the two models of Wan 2.2."""
    network, cls, model, noise, context = small
    settings = settings_of(cls, 3, 4, [0.97, 0.8, 0.5, 0.2], 3.0)
    head = new_head(network, settings, 0.3)
    patched, sampler, sigmas = load(model, head, settings)
    condition, heats, cooled = [[context, {}]], [], gmflow.Mixture.cooled
    monkeypatch.setattr(gmflow.Mixture, 'cooled', lambda self, heat: heats.append(heat) or cooled(self, heat))

    def part(state, sigmas, noise):
        return comfy.sample.sample_custom(patched, noise, 1.0, sampler, sigmas, condition, condition, state, disable_pbar=True, seed=0)
    whole = part(torch.zeros_like(noise), sigmas, noise)
    half = part(torch.zeros_like(noise), sigmas[:3], noise)
    assert torch.allclose(part(half, sigmas[2:], torch.zeros_like(noise)), whole, atol=1e-4)
    assert heats == pytest.approx([0.3] * 6)


def test_an_ordinary_sampler_gets_the_mean(case, load):
    network, cls, model, shape, conditions = case
    settings = settings_of(cls, 3, 2, [0.9, 0.4], 3.0)
    patched, _, sigmas = load(model, new_head(network, settings, 0.0), settings)
    noise, context = torch.randn(shape), torch.randn(1, 7, WIDTH)
    euler = comfy.samplers.sampler_object('euler')
    ours, plain = (sampled(m, euler, sigmas, noise, context) for m in (patched, model))
    assert torch.allclose(ours, plain, atol=1e-4 * plain.abs().max())


@pytest.fixture
def small(importable):  # noqa: F811
    torch.manual_seed(0)
    network = randomize(flux())
    cls = importlib.import_module('models.flux').FluxPipeline
    shape, conditions = NETWORKS['flux'][3:]
    return network, cls, patcher(network, KIND.FLUX, conditions), torch.randn(shape), torch.randn(1, 7, WIDTH)


def test_the_node_again_on_a_model_that_is_loaded(small, load):
    """With other settings, with another file, and the model without it afterwards."""
    network, cls, model, noise, context = small
    settings = settings_of(cls, 3, 2, [1.0, 0.6], 3.0)
    heads = [new_head(network, settings, noise) for noise in (0.3, 0.6)]
    alone = []
    for head, temperature in ((heads[0], 0.1), (heads[0], 1.0), (heads[1], 0.1)):
        fresh = copy.deepcopy(network)
        found = [sampled(*load(m, head, settings, temperature=temperature), noise, context)
                 for m in (patcher(fresh, KIND.FLUX, NETWORKS['flux'][4]), model)]
        assert torch.equal(*found)
        alone.append(found[0])
    assert not torch.equal(alone[0], alone[1]) and not torch.allclose(alone[0], alone[2], atol=1e-3)
    patched = load(model, heads[0], settings)[0]
    with pytest.raises(ValueError, match='already'):
        load(patched, heads[0], settings)


@pytest.mark.parametrize('length', [5, 7])
def test_a_second_forward_of_a_step_is_refused(small, load, length):
    """cfg: in one batch with the first where the captions are as long, else on its own."""
    network, cls, model, noise, context = small
    settings = settings_of(cls, 3, 2, [1.0, 0.6], 3.0)
    patched, sampler, sigmas = load(model, new_head(network, settings, 0.3), settings)

    def run(cfg, model=patched):
        return comfy.sample.sample_custom(model, noise, cfg, sampler, sigmas, [[context, {}]], [[torch.randn(1, length, WIDTH), {}]],
                                          torch.zeros_like(noise), disable_pbar=True, seed=0)
    assert run(1.0).isfinite().all()
    with pytest.raises(ValueError, match='one forward for each step'):
        run(3.0)
    with pytest.raises(ValueError, match='connect the MODEL output'):
        run(1.0, model)


def test_a_file_of_another_model_is_refused(small, load):
    network, cls, model, *_ = small
    settings = settings_of(cls, 3, 2, [1.0, 0.6], 3.0)
    head = gmflow.MixtureHead(torch.nn.Linear(32, 64), 3, 4)
    with pytest.raises(ValueError, match='not of this model'):
        load(model, head, settings)


@pytest.mark.parametrize('name', ['flux', 'sdxl', 'cosmos_predict2'])
def test_the_first_step_from_noise_alone(name, load, importable):  # noqa: F811
    make, module, kind, shape, conditions = NETWORKS[name]
    kind = KIND.FLOW_COSMOS if name == 'cosmos_predict2' else kind
    torch.manual_seed(0)
    network = randomize(make())
    cls = of_class(getattr(importlib.import_module(f"models.{module.split('.')[0]}"), module.split('.')[1]))
    settings = settings_of(cls, 3, 2, [1.0, 0.5], 3.0)
    patched, sampler, sigmas = load(patcher(network, kind, conditions), new_head(network, settings, 0.3), settings)
    assert sigmas.isfinite().all() and sigmas[0] > sigmas[1] > 0
    assert sampled(patched, sampler, sigmas, torch.randn(shape), torch.randn(1, 7, WIDTH)).isfinite().all()


def z_image():
    pipe = loaded('z_image', 'ZImagePipeline', tiny.tiny_z_image())
    # ComfyUI pads a caption to a multiple of 32.
    return pipe, (1, 16, 8, 12), text(32, 24), 'ZImage', KIND.FLOW, {'num_tokens': 32}


def flux2():
    pipe = loaded('flux2', 'Flux2Pipeline', tiny.tiny_flux2(False), is_32b=False)
    pipe.latent_format = types.SimpleNamespace(process_in=lambda x: x)
    pipe.offloader_double = pipe.offloader_single = pipe.offloader
    return pipe, (1, 32, 6, 4), text(9, 24), 'Flux2', KIND.FLUX, {}


def krea2():
    pipe = loaded('krea2', 'Krea2Pipeline', tiny.tiny_krea2())
    return pipe, (1, 16, 1, 8, 12), text(9, 32), 'Krea2', KIND.FLUX, {}


def ernie_image():
    pipe = loaded('ernie_image', 'ErnieImagePipeline', tiny.tiny_ernie_image())
    return pipe, (1, 32, 6, 8), text(9, 24), 'ErnieImage', KIND.FLOW, {}


def moss_image():
    fixtures = importlib.import_module('test.test_moss_image')
    pipe = fixtures.loaded_pipeline(fixtures.tiny_reference())
    pipe.noise_sampler = NoiseLevelSampler('logit_normal', -1.09, 1.0, 1.0, 0.1, 1.0, 0.1, 0.9)
    pipe.distill = None
    return pipe, (1, 128, 4, 6), {'prompt_embeds': [torch.randn(9, 48)]}, 'MOSSImage', KIND.FLOW, {}


@pytest.mark.parametrize('build, temperature', [(z_image, None), (z_image, 0.7), (flux2, None), (krea2, None), (ernie_image, None), (moss_image, None)])
def test_the_node_makes_what_the_previews_of_the_training_make(build, temperature, tmp_path, monkeypatch):
    monkeypatch.setattr(mixture, 'is_main_process', lambda: False)
    # As on an NVIDIA card, where the memory of a forward of MOSS-Image is not the mixture's to keep.
    monkeypatch.setattr(comfy.model_prefetch, 'malloc_graph_enabled', lambda device: True)

    def begin(device):
        assert not comfy.model_prefetch.malloc_graph_enabled(device), 'in memory that is used again'
    monkeypatch.setattr(comfy.model_prefetch, 'malloc_graph_begin', begin)
    pipe, shape, batch, supported, kind, conditions = build()
    context = next(value for key, value in batch.items() if key != 'attention_mask_0')[0][None]
    network = copy.deepcopy(pipe.diffusion_model if hasattr(pipe, 'diffusion_model') else pipe.transformer)
    table = {'components': 3, 'policy_substeps': 16, 'final_step_scale': 0.5, 'seed': 0, 'policy_temperature': temperature}
    head = mixture.install(pipe, table)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in head.tensors().values():
            p += 0.02 * torch.randn(p.shape, generator=generator)
    layers = pipe.to_layers()
    mixture.wrap(head, layers)
    settings = {**pipe.preview_settings(False), **table, 'steps': 3, 'cfg': 1.0, 'sampler': 'euler', 'sigmas': None, 'turbo': True,
                'mixture': True, 'shift': None, 'seed': 5}
    sample = sample_for(settings, (shape[-1] * 16, shape[-2] * 16, 1))
    batch = {'latents': torch.zeros(shape), 'mask': None, 'caption': ['a cat'], **batch}
    sample.batches = {'cond': batch, 'uncond': batch}

    @torch.no_grad()
    def run(features, branch, step):
        for layer in layers:
            features = layer(features)
        return features
    with mixture.mode(pipe, 'mixture'):
        expected = mixture.sample_mixture(pipe, sample, run)
    schedule = Schedule(pipe, sample, pipe.rl_denoiser(sample.batches))
    numbers = schedule.numbers()
    path = tmp_path / 'turbo_head.safetensors'
    mixture.write_head(path, {key: p.detach() for key, p in head.tensors().items()}, pipe, table,
                       {'steps': 3, 'shift': schedule.shift, 'model': 'tiny', 'sigmas': numbers['shares']}, numbers['curve'])
    monkeypatch.setattr(nodes.folder_paths, 'get_full_path_or_raise', lambda folder, name: str(path), raising=False)
    model = patcher(network, kind, conditions, **getattr(comfy.supported_models, supported).sampling_settings)
    patched, sampler, sigmas = nodes.TurboGMFlow().load(model, path.name, 0, 0.0, -1.0)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(5))
    found = sampled(patched, sampler, sigmas, noise, context)
    torch.testing.assert_close(found, expected, atol=1e-3 * float(expected.abs().max()), rtol=0)


def test_comfyui_finds_the_node_in_a_copy_of_the_folder(tmp_path):
    """As its load_custom_node does."""
    folder = shutil.copytree(Path(gmflow.__file__).parent, tmp_path / 'turbo_gmflow', ignore=shutil.ignore_patterns('__pycache__'))
    name = str(folder).replace('.', '_x_')
    spec = importlib.util.spec_from_file_location(name, folder / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        assert not hasattr(module, 'WEB_DIRECTORY') and not hasattr(module, 'comfy_entrypoint')
        assert set(module.NODE_CLASS_MAPPINGS) == set(module.NODE_DISPLAY_NAME_MAPPINGS) == {'TurboGMFlow'}
    finally:
        for key in [key for key in sys.modules if key.startswith(name)]:
            del sys.modules[key]


def video_with_sound(name):
    if name == 'ltx2':
        from models.ltx2 import LTX2Pipeline as cls
        return tiny.tiny_ltx2(), cls, 'LTXAV', KIND.FLUX, {'shift': 3.0}, 48, [(1, 16, 3, 4, 6), (1, 8, 5, 16)]
    from models.minimax_h3 import MinimaxH3Pipeline as cls
    settings = {'shift': 12.0, 'audio_shift': 3.0}
    return tiny.tiny_minimax_pair()[1], cls, 'MiniMaxH3', KIND.FLOW_AV, settings, 40, [(1, 24, 2, 4, 6), (1, 32, 2, 5)]


@pytest.mark.parametrize('name', ['ltx2', 'minimax_h3'])
def test_a_video_with_sound(name, load, importable):  # noqa: F811
    """The mixture is for the video. Both go the way of Euler where the mixture is one narrow component."""
    torch.manual_seed(0)
    network, cls, base, kind, sampling, width, shapes = video_with_sound(name)
    config = types.SimpleNamespace(
        unet_config={'disable_unet_model_creation': True}, latent_format=comfy.latent_formats.LatentFormat(), manual_cast_dtype=None,
        sampling_settings=sampling, memory_usage_factor=1.0, optimizations={}, custom_operations=None)
    model = getattr(comfy.model_base, base)(config, kind)
    network.dtype = torch.float32
    model.diffusion_model = network.eval().requires_grad_(False)
    model = comfy.model_patcher.ModelPatcher(model, torch.device('cpu'), torch.device('cpu'))
    settings = settings_of(cls, 3, 4, [0.97, 0.8, 0.5, 0.2], sampling['shift'])
    head = new_head(network, settings, 0.0)
    with torch.no_grad():
        head.layers.logstds[-1].weight.zero_()
        head.layers.logstds[-1].bias.fill_(-12.0)
    patched, sampler, sigmas = load(model, head, settings)
    noise, context = comfy.nested_tensor.NestedTensor([torch.randn(shape) for shape in shapes]), torch.randn(1, 7, width)

    def made(model, sampler):
        condition = [[context, {}]]
        latent = comfy.nested_tensor.NestedTensor([torch.zeros(shape) for shape in shapes])
        return comfy.sample.sample_custom(model, noise, 1.0, sampler, sigmas, condition, condition, latent, disable_pbar=True,
                                          seed=0).unbind()
    ours, euler = made(patched, sampler), made(model, comfy.samplers.sampler_object('euler'))
    assert [tuple(x.shape) for x in ours] == shapes
    for found, expected in zip(ours, euler):
        assert (found - expected).abs().max() < 2e-3 * expected.abs().max()
