"""LoKr adapters of Flux (saved, continued, merged, read by ComfyUI), and the merge of what SD3 and AuraFlow save."""

import copy
import pathlib
import sys

import pytest
import safetensors.torch
import torch

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / 'submodules/ComfyUI')]

import comfy.lora  # noqa: E402
import comfy.utils  # noqa: E402
import diffusers  # noqa: E402

from models import base, flux  # noqa: E402
from models.auraflow import AuraFlowPipeline  # noqa: E402
from models.sd3 import SD3Pipeline  # noqa: E402
from utils.adapter_merge import MergeAdapter  # noqa: E402

HIDDEN = 16


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setattr(base, 'is_main_process', lambda: False)


def config_of(kind, rank=2):
    config = {'type': kind, 'rank': rank, 'alpha': rank, 'dtype': torch.float32}
    return config | ({'dropout': 0.0} if kind == 'lora' else {'decompose_factor': 4, 'rank_dropout': 0.0})


def wrapped(cls, transformer, kind='lokr', rank=2, pipeline=None):
    pipe = object.__new__(cls)
    pipe.__dict__['transformer'] = transformer
    pipe.__dict__['diffusers_pipeline'] = pipeline
    pipe.__dict__['config'] = {'adapter': config_of(kind, rank)}
    return pipe


def tiny_flux(**kwargs):
    torch.manual_seed(0)
    transformer = diffusers.FluxTransformer2DModel(
        patch_size=1, in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=8, num_attention_heads=2,
        joint_attention_dim=8, pooled_projection_dim=8, axes_dims_rope=[2, 2, 4])
    pipeline = diffusers.FluxPipeline(None, None, None, None, None, None, transformer)
    return wrapped(flux.FluxPipeline, transformer, pipeline=pipeline, **kwargs)


def tiny_sd3(**kwargs):
    torch.manual_seed(0)
    transformer = diffusers.SD3Transformer2DModel(
        sample_size=8, patch_size=1, in_channels=4, num_layers=2, attention_head_dim=8, num_attention_heads=2,
        joint_attention_dim=8, caption_projection_dim=16, pooled_projection_dim=8, out_channels=4)
    return wrapped(SD3Pipeline, transformer, pipeline=diffusers.StableDiffusion3Pipeline, **kwargs)


def tiny_auraflow(**kwargs):
    torch.manual_seed(0)
    transformer = diffusers.AuraFlowTransformer2DModel(
        sample_size=8, patch_size=2, in_channels=4, num_mmdit_layers=1, num_single_dit_layers=1, attention_head_dim=8,
        num_attention_heads=2, joint_attention_dim=8, caption_projection_dim=16, out_channels=4, pos_embed_max_size=16)
    return wrapped(AuraFlowPipeline, transformer, pipeline=diffusers.AuraFlowPipeline, **kwargs)


def trained(pipe, folder):
    """An adapter with random weights, saved as utils/saver.py does; the weights the adapted model stands for."""
    pipe.configure_adapter(dict(pipe.config['adapter']))
    state = {}
    with torch.no_grad():
        for p in pipe.transformer.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.3)
                state[p.original_name.replace('.default', '')] = p.detach().clone()
    pipe.save_adapter(folder, state)
    merged = copy.deepcopy(pipe.lora_model).merge_and_unload()
    return {k: v.detach().clone() for k, v in merged.state_dict().items()}


def assert_same(weights, wanted, start):
    assert weights.keys() == wanted.keys()
    moved = 0
    for name, value in wanted.items():
        torch.testing.assert_close(weights[name], value, msg=name)
        moved += not torch.equal(value, start[name])
    assert moved > 5


@pytest.mark.parametrize('rank', [2, 64])       # both factors of a layer whole, or the larger one in two parts
def test_a_flux_lokr_is_saved_and_continued(tmp_path, rank):
    pipe = tiny_flux(rank=rank)
    trained(pipe, tmp_path)
    fresh = tiny_flux(rank=rank)
    fresh.config['adapter']['init_from_existing'] = str(tmp_path)
    fresh.configure_adapter(fresh.config['adapter'])
    fresh.load_adapter_weights(str(tmp_path))
    a, b = ({n: p for n, p in x.transformer.named_parameters() if p.requires_grad} for x in (pipe, fresh))
    assert a.keys() == b.keys() and any('lokr_w1' in n for n in a)
    for name in a:
        assert torch.equal(a[name], b[name]), name
    fresh.save_adapter(tmp_path, {p.original_name.replace('.default', ''): p.detach() for p in b.values()})


@pytest.mark.parametrize('kind,continued_as', [('lokr', 'lora'), ('lora', 'lokr')])
def test_a_flux_adapter_is_not_continued_as_another_type(tmp_path, kind, continued_as):
    trained(tiny_flux(kind=kind), tmp_path)
    fresh = tiny_flux(kind=continued_as)
    with pytest.raises(RuntimeError, match='is not in the model parameters'):
        fresh.load_adapter_weights(str(tmp_path))


@pytest.mark.parametrize('rank', [2, 64])
@pytest.mark.parametrize('named', ['folder', 'file'])
def test_a_flux_lokr_is_merged(tmp_path, rank, named):
    wanted = trained(tiny_flux(rank=rank), tmp_path)
    fresh = tiny_flux(kind='lora')
    frozen = next(iter(fresh.transformer.parameters())).requires_grad_(False)
    start = {k: v.clone() for k, v in fresh.transformer.state_dict().items()}
    path = tmp_path if named == 'folder' else tmp_path / 'adapter_model.safetensors'
    fresh.fuse_adapters_into_denoiser([MergeAdapter(str(path), 1.0)])
    assert_same(fresh.transformer.state_dict(), wanted, start)
    for name, p in fresh.transformer.named_parameters():
        assert p.original_name == name and p.requires_grad == (p is not frozen)


def test_a_flux_lokr_is_merged_at_its_weight(tmp_path):
    wanted = trained(tiny_flux(), tmp_path)
    fresh = tiny_flux()
    start = {k: v.clone() for k, v in fresh.transformer.state_dict().items()}
    fresh.fuse_adapters_into_denoiser([MergeAdapter(str(tmp_path), 0.25)])
    assert_same(fresh.transformer.state_dict(), {k: start[k] + 0.25 * (v - start[k]) for k, v in wanted.items()}, start)


def test_a_flux_lokr_without_its_config_is_refused(tmp_path):
    trained(tiny_flux(), tmp_path)
    (tmp_path / 'adapter_config.json').unlink()
    with pytest.raises(RuntimeError, match='no adapter_config.json'):
        tiny_flux().fuse_adapters_into_denoiser([MergeAdapter(str(tmp_path), 1.0)])


@pytest.mark.parametrize('rank', [2, 64])
def test_comfyui_reads_the_saved_flux_lokr(tmp_path, rank):
    start = {k: v.clone() for k, v in tiny_flux().transformer.state_dict().items()}
    wanted = trained(tiny_flux(rank=rank), tmp_path)
    saved = safetensors.torch.load_file(tmp_path / 'adapter_model.safetensors')
    # As comfy.lora.model_lora_keys_unet maps the diffusers names of a Flux.
    names = comfy.utils.flux_to_diffusers({'depth': 1, 'depth_single_blocks': 1, 'hidden_size': HIDDEN})
    keys = {'transformer.' + k.removesuffix('.weight'): to for k, to in names.items() if k.endswith('.weight')}
    patches = comfy.lora.load_lora(saved, keys)
    read = {key for patch in patches.values() for key in patch.loaded_keys}
    assert read == set(saved)
    checked = 0
    for name, to in names.items():
        # Some names are those of Flux 2.
        if to not in patches or name not in start:
            continue
        patch, checked = patches[to], checked + 1
        weight = patch.calculate_weight(start[name].clone(), name, 1.0, 1.0, None, lambda x: x)
        torch.testing.assert_close(weight, wanted[name], msg=name)
    assert checked == len(patches) > 10


@pytest.mark.parametrize('make', [tiny_sd3, tiny_auraflow])
@pytest.mark.parametrize('kind', ['lora', 'lokr'])
def test_what_sd3_and_auraflow_save_is_merged(tmp_path, make, kind):
    wanted = trained(make(kind=kind), tmp_path)
    fresh = make(kind=kind)
    start = {k: v.clone() for k, v in fresh.transformer.state_dict().items()}
    fresh.fuse_adapters_into_denoiser([MergeAdapter(str(tmp_path), 1.0)])
    assert_same(fresh.transformer.state_dict(), wanted, start)
