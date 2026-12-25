"""Cosmos 1's own network (GeneralDIT) and the layers of models/cosmos.py on the CPU. What it takes from NVIDIA Transformer Engine, which
needs a GPU, is written in PyTorch here."""

import importlib.machinery
import sys
import types
from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from test.test_preview_models import importable  # noqa: F401
from utils.unsloth_utils import unsloth_checkpoint


class DotProductAttention(nn.Module):
    def __init__(self, heads, width, qkv_format='bshd', **_):
        super().__init__()
        self.to_heads_first = (1, 2, 0, 3) if qkv_format == 'sbhd' else (0, 2, 1, 3)
        self.back = (2, 0, 1, 3) if qkv_format == 'sbhd' else (0, 2, 1, 3)

    def forward(self, q, k, v, **_):
        out = F.scaled_dot_product_attention(*(t.permute(self.to_heads_first) for t in (q, k, v)))
        return out.permute(self.back).flatten(2).contiguous()


def apply_rotary_pos_emb(x, angles, tensor_format='bshd', fused=True):
    a, b = x.chunk(2, -1)
    angles = angles[..., :x.shape[-1] // 2]
    angles = angles if tensor_format == 'sbhd' else angles.transpose(0, 1)
    return torch.cat([a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()], -1).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(width)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


@pytest.fixture
def cosmos(monkeypatch, importable):  # noqa: F811
    """(the network, its layers)"""
    # Loads peft and the VAEs of diffusers first: accelerate looks for the real transformer_engine there.
    import models.wan.wan  # noqa: F401
    from diffusers import AutoencoderKL  # noqa: F401

    def ours(name):
        return name == 'models.cosmos' or name.split('.')[0] == 'cosmos1'
    for name in filter(ours, list(sys.modules)):
        monkeypatch.delitem(sys.modules, name)

    def module(name, **attributes):
        made = types.ModuleType(name)
        made.__spec__ = importlib.machinery.ModuleSpec(name, None)
        vars(made).update(attributes)
        monkeypatch.setitem(sys.modules, name, made)
        return made
    attention = module('transformer_engine.pytorch.attention', DotProductAttention=DotProductAttention, apply_rotary_pos_emb=apply_rotary_pos_emb)
    module('transformer_engine', pytorch=module('transformer_engine.pytorch', RMSNorm=RMSNorm, attention=attention))
    module('cosmos1.models.diffusion.inference', __path__=[])
    module('cosmos1.models.diffusion.inference.inference_utils', load_model_by_config=None)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    for cls in (nn.Module, torch.Tensor):
        monkeypatch.setattr(cls, 'cuda', lambda self, *args, **kwargs: self)

    import models.cosmos
    from cosmos1.models.diffusion.networks.general_dit import GeneralDIT
    torch.manual_seed(0)
    network = GeneralDIT(
        max_img_h=16, max_img_w=16, max_frames=8, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1, model_channels=48,
        num_blocks=4, num_heads=2, block_x_format='THWBD', crossattn_emb_channels=12, pos_emb_cls='rope3d', pos_emb_learnable=False,
        affline_emb_norm=True, use_adaln_lora=True, adaln_lora_dim=8, extra_per_block_abs_pos_emb=True,
        extra_per_block_abs_pos_emb_type='learnable')
    for p in network.parameters():
        if not p.any():
            nn.init.normal_(p, std=0.02)

    def scaling(sigma):
        total = sigma ** 2 + 0.25
        return 0.25 / total, 0.5 * sigma / total.sqrt(), 1 / total.sqrt(), sigma.log() / 4
    pipe = types.SimpleNamespace(transformer=network, vae=types.SimpleNamespace(spatial_compression=8), model=types.SimpleNamespace(scaling=scaling))
    yield network, models.cosmos.CosmosPipeline.to_layers(pipe)
    for name in filter(ours, list(sys.modules)):
        del sys.modules[name]


def batch_of(count):
    sigma = torch.tensor([0.7, 2.0, 0.1])[:count]
    g = torch.Generator().manual_seed(1)
    noisy, clean, text = (torch.randn(3, *shape, generator=g)[:count] for shape in ((16, 2, 8, 12), (16, 2, 8, 12), (9, 12)))
    return noisy, clean, sigma.log() / 4, text, sigma


def through(layers, inputs, call=lambda layer, x: layer(x)):
    x = tuple(t.clone() for t in inputs)
    for layer in layers:
        x = call(layer, x)
    return x


def test_a_batch_gives_each_sample_what_it_gets_alone(cosmos):
    """The frame rate, the picture size and the padding mask were made for a batch of one."""
    _, layers = cosmos
    inputs = batch_of(3)
    with torch.no_grad():
        together, weights = through(layers, inputs)
        for i in range(3):
            alone, weight = through(layers, [t[i:i + 1] for t in inputs])
            torch.testing.assert_close(together[i:i + 1], alone, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(weights[i:i + 1], weight)
    assert (together[0] - together[1]).abs().max() > 0.1


@pytest.mark.parametrize('kind', ['non-reentrant', 'reentrant', 'unsloth'])
def test_blocks_without_a_checkpoint_train_the_same(cosmos, kind):
    network, layers = cosmos
    run = {'non-reentrant': partial(checkpoint, use_reentrant=False), 'reentrant': partial(checkpoint, use_reentrant=True),
           'unsloth': unsloth_checkpoint}[kind]
    runs = []
    network.blocks['block0'].register_forward_pre_hook(lambda *_: runs.append(0))
    grads = []
    for checkpointed in (0, 3, len(layers)):
        def call(layer, x):
            return run(lambda *x: layer(x), *x) if layer in layers[:checkpointed] else layer(x)
        network.zero_grad()
        output, _ = through(layers, [t.requires_grad_() for t in batch_of(2)], call)
        (output.float() * torch.linspace(-1, 1, output.numel()).view_as(output)).sum().backward()
        grads.append({name: p.grad.clone() for name, p in network.named_parameters() if p.grad is not None and p.grad.any()})
    assert len(runs) == 1 + 2 + 2 and len(grads[0]) > 50
    for other in grads[1:]:
        assert other.keys() == grads[0].keys()
        for name, grad in grads[0].items():
            torch.testing.assert_close(other[name], grad, atol=1e-6, rtol=1e-5, msg=name)
