"""Beers / Cheers-V2 in plain PyTorch: a Qwen3-VL language model and ViT with pixel-space diffusion heads.

Beers (https://github.com/ernie-research/Beers) draws an image by denoising its RGB pixels inside the
language model. The pixels are cut into 16x16x3 patches (768 values), the noisy patches go through the
Qwen3-VL ViT, the 2x2-merged ViT tokens take the place of the <|image_pad|> tokens of the sequence, and the
language model reads the whole sequence, the image block bidirectionally. A two-level head turns the
hidden states at the image positions into a prediction of the clean pixels (x0):

    low head   (LM width, on the merged 2x2 tokens)  ->  un-merged to one token per patch
    HiGate     fuses it with the ViT patch-embedding features of the noisy patches
    high head  (ViT width, per patch)                ->  768 values per patch, then an optional post transformer

This is a port of the Hugging Face remote code of ernie-research/Beers-* (modeling_cheers_v2.py), cut to what
training needs and written for the pipeline: no transformers classes, every module reachable by its checkpoint
name, batched tensors instead of packed varlen ones. Weights load under the checkpoint's own names.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

IMG_PAD_ID = 151655
BOI_ID = 151652
EOI_ID = 151653
TIME_TOKEN_ID = 151661
IM_START_ID = 151644
IM_END_ID = 151645
EOS_ID = 151645
PIXEL_TOKEN_DIM = 3 * 16 * 16
SIGMA_MIN = 0.003 / 1.002
HEAD_PREFIXES = ('time_token.', 'cheers_time_embeddings.', 'diffusion_head_', 'cheers_hi_gate.')


@dataclass
class TextConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    rope_theta: float = 5000000.0
    mrope_section: tuple = (24, 20, 20)
    tie_word_embeddings: bool = True
    attention_bias: bool = False


@dataclass
class VisionConfig:
    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    in_channels: int = 3
    out_hidden_size: int = 2560
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: tuple = (5, 11, 17)
    hidden_act: str = 'gelu_pytorch_tanh'


@dataclass
class HeadConfig:
    """The `transfusion_config` of a Beers checkpoint. The defaults are the Beers-SFT 4B head."""
    adaln_dim: int = 1024
    frequency_embedding_size: int = 1024
    time_token_freq_dim: int = 256
    low_num_layers: int = 4
    low_patch_size: int = 2
    high_num_layers: int = 6
    high_embed_dim: int = 1024
    high_num_heads: int = 16
    high_num_kv_heads: int = 16
    high_patch_size: int = 1
    high_output_dim: int = PIXEL_TOKEN_DIM
    high_post_num_layers: int = 3
    diffusion_head_qk_norm: bool = True
    hi_bottleneck_dim: int = 64
    latent_noise: bool = False
    latent_output: bool = False


@dataclass
class BeersConfig:
    text: TextConfig = field(default_factory=TextConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    has_heads: bool = True
    model_type: str = 'cheers_v2'

    @property
    def merge(self):
        return self.vision.spatial_merge_size

    @property
    def patch(self):
        return self.vision.patch_size


def _fields(cls, data):
    names = {f for f in cls.__dataclass_fields__}
    return {k: v for k, v in data.items() if k in names}


def parse_config(data, head_overrides=None):
    """BeersConfig from a config.json dict: a cheers_v2 checkpoint, or a plain qwen3_vl one (heads are then
    sized from the language model and the ViT and start untrained)."""
    model_type = data.get('model_type')
    if model_type not in ('cheers_v2', 'qwen3_vl'):
        raise ValueError(f"config.json has model_type {model_type!r}: expected 'cheers_v2' (a Beers checkpoint) "
                         "or 'qwen3_vl' (a dense Qwen3-VL model)")
    text = dict(data['text_config'])
    if text.get('model_type', 'qwen3_vl_text') != 'qwen3_vl_text':
        raise ValueError(f"text_config.model_type {text.get('model_type')!r}: only dense Qwen3-VL (qwen3_vl_text) "
                         'is supported, not the MoE variants')
    rope = text.get('rope_scaling') or text.get('rope_parameters') or {}
    text['rope_theta'] = float(text.get('rope_theta', rope.get('rope_theta', 5000000.0)))
    text['mrope_section'] = tuple(rope.get('mrope_section', (24, 20, 20)))
    text.setdefault('tie_word_embeddings', data.get('tie_word_embeddings', True))
    text_cfg = TextConfig(**_fields(TextConfig, text))
    if 'head_dim' not in text:
        text_cfg.head_dim = text_cfg.hidden_size // text_cfg.num_attention_heads
    vision = dict(data['vision_config'])
    vision['deepstack_visual_indexes'] = tuple(vision.get('deepstack_visual_indexes', ()))
    vision_cfg = VisionConfig(**_fields(VisionConfig, vision))
    if vision_cfg.patch_size != 16 or vision_cfg.temporal_patch_size != 2 or vision_cfg.spatial_merge_size != 2 \
            or vision_cfg.in_channels != 3:
        raise ValueError('Beers needs a ViT with 16x16 patches, temporal patch 2, 2x2 merge and RGB input')
    has_heads = model_type == 'cheers_v2'
    if has_heads:
        head = dict(data.get('transfusion_config') or {})
        head_cfg = HeadConfig(**_fields(HeadConfig, head))
    else:
        head_cfg = HeadConfig(high_embed_dim=vision_cfg.hidden_size, high_num_heads=vision_cfg.num_heads,
                              high_num_kv_heads=vision_cfg.num_heads)
    for key, value in (head_overrides or {}).items():
        setattr(head_cfg, key, value)
    if head_cfg.latent_noise or head_cfg.latent_output:
        raise ValueError('This Beers checkpoint diffuses in a VAE latent space (latent_noise / latent_output), '
                         'which is not supported: only the pixel-space models are')
    if head_cfg.high_embed_dim != vision_cfg.hidden_size or head_cfg.high_patch_size != 1 \
            or head_cfg.low_patch_size != 2 or head_cfg.high_output_dim != PIXEL_TOKEN_DIM:
        raise ValueError('Unsupported transfusion_config: the high head must run at the ViT width on single '
                         'patches, the low head on 2x2 merges, and output 768 values per patch')
    return BeersConfig(text_cfg, vision_cfg, head_cfg, has_heads, model_type)


def load_config(path, head_overrides=None):
    path = Path(path)
    file = path / 'config.json' if path.is_dir() else path
    with open(file) as f:
        return parse_config(json.load(f), head_overrides)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: [B, H, L, D]; cos, sin: [B, L, R] with R <= D: the first R dims rotate."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary = cos.shape[-1]
    if rotary == q.shape[-1]:
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    q_rot, q_pass = q[..., :rotary], q[..., rotary:]
    k_rot, k_pass = k[..., :rotary], k[..., rotary:]
    return (torch.cat([q_rot * cos + rotate_half(q_rot) * sin, q_pass], dim=-1),
            torch.cat([k_rot * cos + rotate_half(k_rot) * sin, k_pass], dim=-1))


class QwenRMSNorm(nn.Module):
    """Qwen3-VL's norm: the weight multiplies after the cast back."""

    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class HeadRMSNorm(nn.Module):
    """The diffusion heads' norm: the weight multiplies before the cast back."""

    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


def text_rope_cos_sin(position_ids, head_dim, theta, mrope_section, dtype):
    """Interleaved M-RoPE of Qwen3-VL. position_ids: [B, 3, L] (t, h, w) -> cos, sin [B, L, head_dim]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=position_ids.device) / head_dim))
    freqs = position_ids[..., None].float() * inv_freq
    out = freqs[:, 0].clone()
    for dim, offset in ((1, 1), (2, 2)):
        index = slice(offset, mrope_section[dim] * 3, 3)
        out[..., index] = freqs[:, dim, :, index]
    emb = torch.cat((out, out), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def repeat_kv(x, groups):
    if groups == 1:
        return x
    b, h, n, d = x.shape
    return x[:, :, None].expand(b, h, groups, n, d).reshape(b, h * groups, n, d)


class TextAttention(nn.Module):
    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = QwenRMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = QwenRMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask):
        shape = (*x.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, repeat_kv(k, self.groups), repeat_kv(v, self.groups),
                                             attn_mask=mask, scale=self.head_dim ** -0.5)
        return self.o_proj(out.transpose(1, 2).reshape(*x.shape[:-1], -1))


class TextMLP(nn.Module):
    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TextDecoderLayer(nn.Module):
    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.self_attn = TextAttention(cfg)
        self.mlp = TextMLP(cfg)
        self.input_layernorm = QwenRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = QwenRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    """Qwen3-VL language model: model.language_model.* in the checkpoint."""

    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TextDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = QwenRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


def _vision_act(name):
    if name in ('gelu_pytorch_tanh', 'gelu_tanh'):
        return lambda x: F.gelu(x, approximate='tanh')
    if name == 'gelu':
        return F.gelu
    if name == 'silu':
        return F.silu
    raise ValueError(f'unsupported ViT activation {name!r}')


class VisionMLP(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=True)
        self.act = _vision_act(cfg.hidden_act)

    def forward(self, x):
        return self.linear_fc2(self.act(self.linear_fc1(x)))


class VisionAttention(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.qkv = nn.Linear(cfg.hidden_size, cfg.hidden_size * 3, bias=True)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)

    def forward(self, x, cos, sin, lengths):
        """x: [N, D] (all images packed); cos, sin: [N, head_dim]; lengths: tokens of each image."""
        n = x.shape[0]
        q, k, v = self.qkv(x).reshape(n, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        dtype = q.dtype
        cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(dtype)
        outs = []
        for q_i, k_i, v_i in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
            o = F.scaled_dot_product_attention(q_i.transpose(0, 1)[None], k_i.transpose(0, 1)[None],
                                               v_i.transpose(0, 1)[None])
            outs.append(o[0].transpose(0, 1))
        return self.proj(torch.cat(outs, dim=0).reshape(n, -1))


class VisionBlock(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.attn = VisionAttention(cfg)
        self.mlp = VisionMLP(cfg)

    def forward(self, x, cos, sin, lengths):
        x = x + self.attn(self.norm1(x), cos, sin, lengths)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.cfg = cfg
        kernel = [cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size]
        self.proj = nn.Conv3d(cfg.in_channels, cfg.hidden_size, kernel_size=kernel, stride=kernel, bias=True)

    def forward(self, x):
        """x: [N, 768], one 16x16x3 patch per row. A still image fills both temporal frames of the Conv3d with the
        same patch, so the Conv3d is a Linear on the sum of its two temporal kernels: the same arithmetic on the same
        weights, fast in any dtype (the Conv3d itself can fall off the fast cuDNN path by orders of magnitude)."""
        weight = self.proj.weight
        w = weight.sum(dim=2).reshape(weight.shape[0], -1)
        return F.linear(x.to(weight.dtype), w.to(weight.dtype), self.proj.bias)


class PatchMerger(nn.Module):
    def __init__(self, cfg: VisionConfig, postshuffle_norm=False):
        super().__init__()
        self.hidden = cfg.hidden_size * cfg.spatial_merge_size ** 2
        self.postshuffle_norm = postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden if postshuffle_norm else cfg.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden, self.hidden)
        self.linear_fc2 = nn.Linear(self.hidden, cfg.out_hidden_size)

    def forward(self, x):
        x = self.norm(x.view(-1, self.hidden) if self.postshuffle_norm else x).view(-1, self.hidden)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


def vision_position_ids(grid, merge):
    """(h, w) of every patch of every image, patches in 2x2 merge-block order: [N, 2]."""
    out = []
    for t, h, w in grid:
        hh, ww = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        shape = (h // merge, merge, w // merge, merge)
        hh = hh.reshape(shape).transpose(1, 2).flatten()
        ww = ww.reshape(shape).transpose(1, 2).flatten()
        out.append(torch.stack([hh, ww], dim=-1).repeat(t, 1))
    return torch.cat(out)


def vision_pos_embed_indices(grid, side, merge):
    """Bilinear (align_corners) resampling of the learned side x side position table to each image's grid:
    (indices [N, 4], weights [N, 4]), patches in merge-block order."""
    indices, weights = [], []
    for t, h, w in grid:
        hs = torch.linspace(0, side - 1, h)
        ws = torch.linspace(0, side - 1, w)
        h0, w0 = hs.int(), ws.int()
        h1, w1 = (h0 + 1).clip(max=side - 1), (w0 + 1).clip(max=side - 1)
        dh, dw = hs - h0, ws - w0
        idx = torch.stack([
            (h0[:, None] * side + w0[None]).flatten(), (h0[:, None] * side + w1[None]).flatten(),
            (h1[:, None] * side + w0[None]).flatten(), (h1[:, None] * side + w1[None]).flatten()], dim=-1)
        wt = torch.stack([
            ((1 - dh)[:, None] * (1 - dw)[None]).flatten(), ((1 - dh)[:, None] * dw[None]).flatten(),
            (dh[:, None] * (1 - dw)[None]).flatten(), (dh[:, None] * dw[None]).flatten()], dim=-1)
        # raster -> merge-block order, repeated for t frames
        def reorder(x):
            x = x.view(h // merge, merge, w // merge, merge, -1).permute(0, 2, 1, 3, 4).reshape(h * w, -1)
            return x.repeat(t, 1)
        indices.append(reorder(idx))
        weights.append(reorder(wt))
    return torch.cat(indices).long(), torch.cat(weights)


class VisionModel(nn.Module):
    """Qwen3-VL ViT: model.visual.* in the checkpoint."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.pos_embed = nn.Embedding(cfg.num_position_embeddings, cfg.hidden_size)
        self.side = int(cfg.num_position_embeddings ** 0.5)
        self.blocks = nn.ModuleList([VisionBlock(cfg) for _ in range(cfg.depth)])
        self.merger = PatchMerger(cfg)
        # The deepstack features are not used by Beers. The mergers are kept so a saved model carries them.
        self.deepstack_merger_list = nn.ModuleList(
            [PatchMerger(cfg, postshuffle_norm=True) for _ in cfg.deepstack_visual_indexes])
        self.deepstack_merger_list.requires_grad_(False)
        head_dim = cfg.hidden_size // cfg.num_heads
        spatial = head_dim // 2
        self.register_buffer('inv_freq', 1.0 / (10000.0 ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial)),
                             persistent=False)

    def rope(self, grid, device):
        ids = vision_position_ids(grid, self.cfg.spatial_merge_size).to(device)
        freqs = (ids[..., None].float() * self.inv_freq.to(device)).flatten(1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def forward(self, pixels, grid):
        """pixels: [N, 768] patches in merge-block order; grid: [[t, h, w], ...] (python ints).
        Returns (merged tokens [N / 4, out_hidden_size], patch-embedding features [N, hidden_size])."""
        device = pixels.device
        patch = self.patch_embed(pixels)
        indices, weights = vision_pos_embed_indices(grid, self.side, self.cfg.spatial_merge_size)
        pos = (self.pos_embed(indices.to(device)) * weights.to(device, patch.dtype)[:, :, None]).sum(1)
        x = patch + pos.to(patch.dtype)
        cos, sin = self.rope(grid, device)
        lengths = [t * h * w for t, h, w in grid]
        for block in self.blocks:
            x = block(x, cos, sin, lengths)
        return self.merger(x), patch


def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimestepEmbedder(nn.Module):
    """The <time> token: sinusoidal(t) -> Linear, GELU, Linear -> LM width."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.fc1 = nn.Linear(frequency_embedding_size, hidden_size, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, t):
        freq = timestep_embedding(t.reshape(-1), self.frequency_embedding_size)
        return self.fc2(F.gelu(self.fc1(freq.to(self.fc1.weight.dtype))))


class DoubleTimestepEmbedder(nn.Module):
    """(low, high) conditioning of the two diffusion heads."""

    def __init__(self, size=1024, max_period=10000):
        super().__init__()
        self.size = size
        self.max_period = max_period
        self.low_fc1 = nn.Linear(size, size)
        self.low_fc2 = nn.Linear(size, size)
        self.high_fc1 = nn.Linear(size, size)
        self.high_fc2 = nn.Linear(size, size)
        self.reset_parameters()

    def reset_parameters(self):
        for fc in (self.low_fc1, self.high_fc1):
            nn.init.normal_(fc.weight, std=0.02)
            nn.init.zeros_(fc.bias)
        for fc in (self.low_fc2, self.high_fc2):
            nn.init.zeros_(fc.weight)
            nn.init.zeros_(fc.bias)

    def forward(self, t):
        freq = timestep_embedding(t.reshape(-1), self.size, self.max_period).to(self.low_fc1.weight.dtype)
        return (self.low_fc2(F.gelu(self.low_fc1(freq))), self.high_fc2(F.gelu(self.high_fc1(freq))))


def head_rope(head_dim, h_ids, w_ids, dtype, base=10000.0):
    """2D rotary embedding of a diffusion head: [N, head_dim // 2] cos and sin (half the head rotates)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim // 4, 2, device=h_ids.device).float() / (head_dim // 4)))
    freqs = torch.cat([h_ids[:, None].float() * inv_freq, w_ids[:, None].float() * inv_freq], dim=-1)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class HeadAttention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, qk_norm):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.head_dim = hidden // heads
        self.qkv_proj = nn.Linear(hidden, (heads + 2 * kv_heads) * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, hidden, bias=False)
        if qk_norm:
            self.q_norm = HeadRMSNorm(self.head_dim)
            self.k_norm = HeadRMSNorm(self.head_dim)
        self.qk_norm = qk_norm

    def forward(self, x, cos, sin):
        """x: [B, S, D]; cos, sin: [S, R] shared by the batch."""
        b, s, _ = x.shape
        q_dim, kv_dim = self.heads * self.head_dim, self.kv_heads * self.head_dim
        q, k, v = self.qkv_proj(x).split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(b, s, self.heads, self.head_dim)
        k = k.view(b, s, self.kv_heads, self.head_dim)
        v = v.view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        q, k = apply_rope(q, k, cos[None].expand(b, -1, -1), sin[None].expand(b, -1, -1))
        groups = self.heads // self.kv_heads
        out = F.scaled_dot_product_attention(q, repeat_kv(k, groups), repeat_kv(v, groups))
        return self.o_proj(out.transpose(1, 2).reshape(b, s, -1))


class HeadMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, hidden * 8, bias=False)
        self.down_proj = nn.Linear(hidden * 4, hidden, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class HeadBlock(nn.Module):
    def __init__(self, hidden, heads, kv_heads, qk_norm):
        super().__init__()
        self.attn = HeadAttention(hidden, heads, kv_heads, qk_norm)
        self.mlp = HeadMLP(hidden)
        self.input_layernorm = HeadRMSNorm(hidden)
        self.post_attention_layernorm = HeadRMSNorm(hidden)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class HeadFinal(nn.Module):
    def __init__(self, hidden, out):
        super().__init__()
        self.norm_final = HeadRMSNorm(hidden)
        self.linear = nn.Linear(hidden, out, bias=True)

    def forward(self, x):
        return self.linear(self.norm_final(x))


class DiffusionHead(nn.Module):
    """One level of the two-level head. A time token (the projected time embedding) leads every image's
    tokens through the blocks and is dropped before the final projection."""

    def __init__(self, embed_dim, heads, kv_heads, patch_size, output_dim, layers, adaln_dim, qk_norm):
        super().__init__()
        self.patch_size = patch_size
        self.time_proj = nn.Linear(adaln_dim, embed_dim, bias=True)
        self.diffusion_head_a = nn.ModuleList([HeadBlock(embed_dim, heads, kv_heads, qk_norm) for _ in range(layers)])
        self.diffusion_head_b = HeadFinal(embed_dim, patch_size * patch_size * output_dim) if output_dim else None
        self.head_dim = embed_dim // heads

    def forward(self, x, time_emb, grid_hw):
        """x: [B, h*w, D] raster tokens of B equal-size images; time_emb: [B, adaln_dim]; grid_hw: (h, w)."""
        h, w = grid_hw
        ids = torch.arange(h * w, device=x.device)
        cos, sin = head_rope(self.head_dim, ids // w, ids % w, x.dtype)
        # the time token does not rotate
        cos = torch.cat([cos.new_ones(1, cos.shape[-1]), cos])
        sin = torch.cat([sin.new_zeros(1, sin.shape[-1]), sin])
        time_token = self.time_proj(time_emb).to(x.dtype)[:, None]
        x = torch.cat([time_token, x], dim=1)
        for block in self.diffusion_head_a:
            x = block(x, cos, sin)
        x = x[:, 1:]
        return x if self.diffusion_head_b is None else self.diffusion_head_b(x)


class PostProjection(nn.Module):
    """Transformer over the 768-value patch predictions of each image."""

    def __init__(self, hidden, heads, kv_heads, layers, qk_norm):
        super().__init__()
        if hidden % heads:
            raise ValueError(f'post-projection width {hidden} is not divisible by {heads} heads')
        self.layers = nn.ModuleList([HeadBlock(hidden, heads, kv_heads, qk_norm) for _ in range(layers)])
        self.head_dim = hidden // heads

    def forward(self, x, grid_hw):
        h, w = grid_hw
        ids = torch.arange(h * w, device=x.device)
        cos, sin = head_rope(self.head_dim, ids // w, ids % w, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return x


class HiGate(nn.Module):
    def __init__(self, dim, bottleneck=64):
        super().__init__()
        self.gate_fc1 = nn.Linear(dim, dim)
        self.gate_fc2 = nn.Linear(dim, 1)
        self.patch_info_norm = nn.LayerNorm(dim)
        self.hi_adapter_fc1 = nn.Linear(dim, bottleneck)
        self.hi_adapter_fc2 = nn.Linear(bottleneck, dim)
        self.hi_info_norm = nn.LayerNorm(dim)
        self.layer_norm = nn.LayerNorm(dim)
        self.reset_parameters()

    def reset_parameters(self):
        for fc in (self.gate_fc1, self.hi_adapter_fc1, self.hi_adapter_fc2):
            nn.init.normal_(fc.weight, std=0.02)
            nn.init.zeros_(fc.bias)
        nn.init.zeros_(self.gate_fc2.weight)
        nn.init.zeros_(self.gate_fc2.bias)

    def forward(self, low, high, keep=None):
        gate = self.gate_fc2(F.silu(self.gate_fc1(low)))
        info = self.hi_adapter_fc2(F.silu(self.hi_adapter_fc1(self.patch_info_norm(high))))
        term = gate * self.hi_info_norm(info)
        if keep is not None:
            term = term * keep.to(term.dtype)
        return self.layer_norm(low + term)


class BeersModel(nn.Module):
    """Every parameter of a Beers checkpoint under its own name (the keys of model.safetensors)."""

    def __init__(self, cfg: BeersConfig):
        super().__init__()
        self.cfg = cfg
        text = cfg.text
        self.model = nn.Module()
        self.model.language_model = TextModel(text)
        self.model.visual = VisionModel(cfg.vision)
        if not cfg.text.tie_word_embeddings:
            self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        head = cfg.head
        self.time_token = TimestepEmbedder(text.hidden_size, head.time_token_freq_dim)
        self.cheers_time_embeddings = DoubleTimestepEmbedder(head.frequency_embedding_size)
        qk = head.diffusion_head_qk_norm
        self.diffusion_head_low = DiffusionHead(
            text.hidden_size, text.num_attention_heads, text.num_key_value_heads, head.low_patch_size,
            head.high_embed_dim, head.low_num_layers, head.adaln_dim, qk)
        self.diffusion_head_high = DiffusionHead(
            head.high_embed_dim, head.high_num_heads, head.high_num_kv_heads, head.high_patch_size,
            head.high_output_dim, head.high_num_layers, head.adaln_dim, qk)
        self.diffusion_head_high_post = (
            PostProjection(head.high_output_dim, head.high_num_heads, head.high_num_kv_heads,
                           head.high_post_num_layers, qk) if head.high_post_num_layers > 0 else None)
        self.cheers_hi_gate = HiGate(head.high_embed_dim, head.hi_bottleneck_dim)

    @property
    def lm(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def head_parameter_prefixes(self):
        return HEAD_PREFIXES

    @torch.no_grad()
    def init_heads(self, seed=0):
        """The initial values of heads a plain Qwen3-VL checkpoint does not have: normal(0, 0.02) weights and zero
        biases in the linear layers (the time embedders' and the gate's own zero-initialised outputs kept), ones in
        the norms. With the zero-initialised gate the first outputs depend on the low head alone."""
        generator = torch.Generator().manual_seed(seed)
        for prefix in self.head_parameter_prefixes():
            for name, module in self.named_modules():
                if not (name + '.').startswith(prefix):
                    continue
                if isinstance(module, nn.Linear):
                    module.weight.copy_(torch.randn(module.weight.shape, generator=generator) * 0.02)
                    if module.bias is not None:
                        module.bias.zero_()
                elif isinstance(module, (HeadRMSNorm, nn.LayerNorm)):
                    module.weight.fill_(1.0)
                    if getattr(module, 'bias', None) is not None:
                        module.bias.zero_()
        for module in (self.cheers_time_embeddings, self.cheers_hi_gate):
            for fc in ('low_fc2', 'high_fc2', 'gate_fc2'):
                if hasattr(module, fc):
                    getattr(module, fc).weight.zero_()

    def predict_pixels(self, tokens, patch_features, t_low, t_high, grid):
        """x0 prediction of the two-level head. tokens: [B, M, D] language-model outputs (after the final norm) at the
        merged positions of B images of the same raw patch grid (h, w), M = h * w / 4 in merge-block order;
        patch_features: [B, h * w, vit width] ViT patch embeddings of the noisy patches in raster order;
        t_low, t_high: [B, adaln_dim]. Returns [B, h * w, 768] in raster order."""
        h, w = grid
        b = tokens.shape[0]
        width = self.cfg.head.high_embed_dim
        low = self.diffusion_head_low(tokens, t_low, (h // 2, w // 2))
        low = low.reshape(b, h // 2, w // 2, width, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(b, h * w, width)
        fused = self.cheers_hi_gate(low, patch_features.to(low.dtype))
        out = self.diffusion_head_high(fused, t_high, (h, w))
        if self.diffusion_head_high_post is not None:
            out = self.diffusion_head_high_post(out, (h, w))
        return out


def un_merge_block(tokens, grid):
    """Tokens in 2x2 merge-block order -> raster order, per image. tokens: [N, D]."""
    out, start = [], 0
    for t, h, w in grid:
        n = t * h * w
        x = tokens[start:start + n].reshape(h // 2, w // 2, 2, 2, -1).permute(0, 2, 1, 3, 4)
        out.append(x.reshape(h * w, -1))
        start += n
    return torch.cat(out)


def pixels_to_tokens(images):
    """Images [B, 3, H, W] (H, W multiples of 32) -> raster patch tokens [B, (H/16)*(W/16), 768] with the
    values of a patch ordered (channel, row, column)."""
    b, c, h, w = images.shape
    x = images.reshape(b, c, h // 16, 16, w // 16, 16).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // 16) * (w // 16), c * 256)


def tokens_to_pixels(tokens, h_patches, w_patches):
    """The inverse of pixels_to_tokens: [B, N, 768] -> [B, 3, H, W]."""
    b = tokens.shape[0]
    x = tokens.reshape(b, h_patches, w_patches, 3, 16, 16).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, 3, h_patches * 16, w_patches * 16)


def tokens_to_vit_input(tokens, h_patches, w_patches):
    """Raster patch tokens [B, N, 768] -> the ViT's input [B * N, 768], the patches in 2x2 merge-block order."""
    b = tokens.shape[0]
    x = tokens.reshape(b, h_patches // 2, 2, w_patches // 2, 2, 768).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b * h_patches * w_patches, 768)


def cheers_sigmas(num_steps, shift, kappa):
    """Decreasing sigma grid of the sampler (step 0 is sigma 1): the 'kappa' two-end-dense schedule."""
    if not 0.0 <= kappa < 1.0:
        raise ValueError(f'kappa must be in [0, 1), got {kappa}')
    out = []
    for i in range(num_steps):
        u = i / num_steps
        x = 1 - (u - kappa * math.sin(2 * math.pi * u) / (2 * math.pi)) * (1 - SIGMA_MIN)
        out.append(shift * x / (1 + (shift - 1) * x))
    return out
