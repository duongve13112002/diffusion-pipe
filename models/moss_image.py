"""MOSS-Image (OpenMOSS-Team/MOSS-Image-Base, -SFT): a 5B single-stream text-to-image DiT.

The transformer is ComfyUI's own MOSS-Image model (comfy.ldm.moss_image.model.MOSSImage), so what
trains here is what ComfyUI runs, and its state-dict names are what ComfyUI and diffusers load. It
is built with q, k and v as separate projections whatever the checkpoint's layout, so adapters
always have that layout. Its forward is cut into pipeline layers below; the blocks run their own
forward, on ComfyUI's differentiable path (models/base.py sets model_management.in_training). Two
things in that forward shape the cut:

  - Every block reads its adaLN parameters from one shared Linear (shared_block_modulation). It
    runs once, in InitialLayer, and its output travels down the pipeline with the hidden states.
  - The model evaluates each sample at its own text length: no token ever attends to padding, and
    each sample has the positions its own length gives. The layers below keep that in one of two
    ways. With [model] packed_attention (the default) samples of several lengths run in one call,
    padded, with positions of their own and a mask that takes the padding out of the keys;
    utils/attention.py packs the keys that are left. Without it samples of equal text length and
    references run together, others separately, and the padding only exists between layers.

Reference images (control_path, control_path_2, ... in a [[directory]]) follow ComfyUI's
index_timestep_zero_isolated layout, its Text Encode MOSS-Image Edit node with edit_format = ai-toolkit:
their latents run through the same blocks at t = 0, attending only to each other, and each block of the
image and text attends to their keys and values too; the text encoder sees the pictures, small, before
the caption. No parameter is added. A batch without references is the text-to-image model, unchanged.

The text encoder is Qwen3.5-9B (last hidden state, MOSS's chat template, at most 4096 tokens),
run through ComfyUI, without its vision tower unless the run has reference images. The VAE is FLUX.2's, normalised by
comfy.latent_formats.Flux2 exactly as the reference pipeline does.

Weights come either from a diffusers directory (diffusers_path, which supplies the transformer,
the text encoder and the VAE), from single files (transformer_path, text_encoder_path, vae_path,
ComfyUI or diffusers layout), or a mix: a component path overrides the same component of
diffusers_path.
"""

import copy
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

import numpy as np
import safetensors.torch
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F
import deepspeed.comm.comm as dist
from tqdm import tqdm

from models.base import ComfyPipeline, ModelWrapper, PreprocessMediaFile, convert_to_rgb, make_contiguous
from utils import attention, fp8_training
from utils.adapter_merge import parse_merge_adapters, repeated_adapters
from utils.captions import validate_caption_dropout_rate
from utils.common import TensorCache, is_main_process, launcher_rank, warn_ignored
from utils.memory_partition import text_encoder_bytes, text_files_bytes
from utils.distillation import distill_loss, distill_warnings, parse_distill_config
from utils.model_teacher import LabelHooks
from utils.offloading import ModelOffloader
from utils.placement import DEFAULT_PLACEMENT, data_rank_of_rank, stage_of_rank
from utils.stream_loss import StreamLayout, StreamMetrics, channel_energy, check_width, parse_stream_loss
from utils.table_source import open_media
from utils.zero_engine import zero_stage
import comfy.latent_formats
import comfy.lora
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.sd1_clip
import comfy.supported_models
import comfy.supported_models_base
import comfy.utils
import comfy.ldm.moss_image.model
from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.moss_image.model import modulated_rms_norm
from comfy.text_encoders import qwen35, qwen_vl


NUM_TRAIN_TIMESTEPS = 1000
# ComfyUI's MOSS-Image fixes these two; every released checkpoint uses them.
FREQ_DIM = 256
ROPE_BASE = 10000.0
MAX_TEXT_TOKENS = 4096
# RoPE tables LayerState keeps at least; more for a batch of many (text length, reference sizes) groups.
ROPE_TABLES = 8
# With [model] packed_attention samples of other lengths share a block call while its padding is at most this share of the
# real tokens. Attention leaves the padding out of its keys, but queries and the block's Linear layers run on it.
MAX_PADDING = 0.25
# [model] max_reference_images: its default is what ComfyUI's Text Encode MOSS-Image Edit takes (image_0 .. image_9);
# above the limit the pictures alone would fill the text encoder's MAX_TEXT_TOKENS.
COMFY_REFERENCE_IMAGES = 10
REFERENCE_IMAGE_LIMIT = 20
# [model] max_reference_tokens: the references of a sample together. The number is Ideogram 4.6's (models/ideogram46.py),
# whose tokens cover 32 x 32 pixels; MOSS's cover 16 x 16.
MAX_REFERENCE_TOKENS = 20480
# The text encoder sees a reference at this area at most (never enlarged), as the node and ai-toolkit show it.
VISION_PIXELS = 384 * 384
PICTURE = 'Picture {}: <|vision_start|><|image_pad|><|vision_end|>'
TEXT_DIM = 4096
LATENT_CHANNELS = 128
# Settings of the reference pipeline (pipeline_moss_image.py / the model cards).
SAMPLE_DEFAULTS = {
    'sample_steps': 50,
    'sample_cfg': 3.0,
    'sample_shift': 5.0,
    'sample_negative_prompt': '',
    'sample_uncond_skip_layers': [22],
    'sample_slg_layers': [],
    'sample_slg_scale': 0.0,
    'sample_slg_start': 0.0,
    'sample_slg_stop': 1.0,
    'sample_seed': 0,
}
# Final pretraining interval of the technical report (Table 6, eq. 4).
NOISE_DEFAULTS = {
    'timestep_sample_method': 'logit_normal',
    'logit_mean': -1.09,
    'logit_std': 0.95,
    'sigma_cutoff': 0.95,
    'uniform_fraction': 0.01,
    'shift': 1.0,
    'min_t': 0.0,
    'max_t': 1.0,
}
# Everything outside the 42 blocks. Kept at `dtype` when diffusion_model_dtype is lower
# precision; the community quantizations leave the same modules unquantized.
KEEP_IN_HIGH_PRECISION = [
    'video_embedder', 'text_embedder', 'time_embedding', 'shared_block_modulation',
    'final_norm_video', 'final_linear_video', 'video_head_modulation',
]
# Keys every MOSS-Image transformer has; a state dict without them is something else.
REQUIRED_TRANSFORMER_KEYS = (
    'video_embedder.bias', 'text_embedder.proj.weight', 'text_embedder.blocks.0.qkv.weight',
    'shared_block_modulation.weight', 'layers.0.q_norm.weight', 'layers.0.proj.ffn_up_gate.weight',
    'final_linear_video.weight', 'video_head_modulation.weight', 'time_embedding.0.bias',
)
DTYPE_NAMES = {
    'bfloat16': torch.bfloat16, 'bf16': torch.bfloat16, 'float32': torch.float32, 'fp32': torch.float32,
    'float16': torch.float16, 'fp16': torch.float16,
    'float8_e4m3fn': torch.float8_e4m3fn, 'float8': torch.float8_e4m3fn, 'float8_e5m2': torch.float8_e5m2,
}


def _dtype(value, key):
    if isinstance(value, torch.dtype):
        return value
    if value not in DTYPE_NAMES:
        raise ValueError(f'{key} must be one of {sorted(DTYPE_NAMES)}, got {value!r}')
    return DTYPE_NAMES[value]


# Each parameter (an adapter's too: PEFT keeps the module path, layers.3.proj.q.lora_A...) belongs
# to one of these, by name. The `<part>_lr` keys of [model] set a part's learning rate.
LR_PARTS = {
    'attn': re.compile(r'layers\.\d+\.(proj\.[qkvo]|q_norm|k_norm)\.'),
    'ffn': re.compile(r'layers\.\d+\.proj\.ffn_(up_gate|down)\.'),
    'norm': re.compile(r'layers\.\d+\.norm[12]\.'),
    'text_refiner': re.compile(r'text_embedder\.'),
    'modulation': re.compile(r'(time_embedding|shared_block_modulation|video_head_modulation)\.'),
    'embed_head': re.compile(r'(video_embedder|final_norm_video|final_linear_video|turbo_head)\.'),
}
BLOCK_INDEX = re.compile(r'layers\.(\d+)\.')
COSINE_ETA_MIN = 1e-6


def rank_and_world_size():
    if not dist.is_initialized():
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def _number(value, key):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{key} must be a number >= 0, got {value!r}')
    return float(value)


def parse_block_lr_scale(value):
    """block_lr_scale: [(first, last, scale, label)], from a list of {blocks, scale} tables.

    blocks is a block index or an inclusive 'first-last' range of them. Ranges may not overlap,
    so which scale a block gets never depends on their order.
    """
    if not isinstance(value, list) or not value:
        raise ValueError("block_lr_scale must be a list of tables like {blocks = '0-9', scale = 0.5}")
    ranges = []
    for i, entry in enumerate(value):
        where = f'block_lr_scale[{i}]'
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a table like {{blocks = '0-9', scale = 0.5}}, got {entry!r}")
        unknown = sorted(set(entry) - {'blocks', 'scale'})
        missing = [key for key in ('blocks', 'scale') if key not in entry]
        if unknown or missing:
            raise ValueError(f'{where}: ' + '; '.join(
                ([f'unknown keys {unknown}'] if unknown else []) + ([f'missing {missing}'] if missing else [])))
        blocks = entry['blocks']
        if isinstance(blocks, int) and not isinstance(blocks, bool):
            first = last = blocks
        elif isinstance(blocks, str) and (m := re.fullmatch(r'\s*(\d+)\s*(?:-\s*(\d+)\s*)?', blocks)):
            first = int(m[1])
            last = int(m[2]) if m[2] is not None else first
        else:
            raise ValueError(f"{where}: blocks must be a block index or a range like '0-9', got {blocks!r}")
        if first < 0 or last < first:
            raise ValueError(f"{where}: blocks {blocks!r} is not a range first-last with 0 <= first <= last")
        ranges.append((first, last, _number(entry['scale'], f'{where}.scale'), f'blocks {first}-{last}'))
    ordered = sorted(ranges)
    for (a_first, a_last, _, a), (b_first, _, _, b) in zip(ordered, ordered[1:]):
        if b_first <= a_last:
            raise ValueError(f'block_lr_scale: {a} and {b} overlap')
    return ranges


class LearningRates:
    """The learning rate of every trainable parameter: its part's `<part>_lr` (default: the
    optimizer's lr), times the block_lr_scale of its block for the parameters of the 42 blocks."""

    def __init__(self, model_config, optimizer_config):
        self.part_lrs = {part: _number(model_config[f'{part}_lr'], f'{part}_lr')
                         for part in LR_PARTS if f'{part}_lr' in model_config}
        self.ranges = parse_block_lr_scale(model_config['block_lr_scale']) if 'block_lr_scale' in model_config else []
        self.active = bool(self.part_lrs or self.ranges)
        self.base_lr = optimizer_config.get('lr')
        if self.active and self.base_lr is None:
            raise ValueError('[optimizer] needs an lr for the <part>_lr keys and block_lr_scale to work from')

    def check_blocks(self, num_blocks):
        beyond = [label for first, last, _, label in self.ranges if last >= num_blocks]
        if beyond:
            raise ValueError(f'block_lr_scale: {", ".join(beyond)} past the last block; this transformer '
                             f'has blocks 0-{num_blocks - 1}')

    def place(self, name):
        """(part, block range label or None, learning rate) of a parameter."""
        part = next((part for part, pattern in LR_PARTS.items() if pattern.match(name)), None)
        if part is None:
            raise RuntimeError(f'MOSS-Image parameter {name} belongs to no learning rate part')
        lr = self.part_lrs.get(part, self.base_lr)
        label = None
        if m := BLOCK_INDEX.match(name):
            block = int(m[1])
            for first, last, scale, range_label in self.ranges:
                if first <= block <= last:
                    lr, label = lr * scale, range_label
                    break
        return part, label, lr

    def check_used(self, names):
        """Refuse settings that change nothing, and settings that leave nothing to train.

        A setting changes nothing when it covers no trainable parameter (a LoRA on the blocks has
        no text refiner parameters, say), or when everything it covers is frozen by another
        setting (block_lr_scale on blocks whose parts all have lr 0). A setting of 0 freezes what
        it covers, which is a change. names: every trainable parameter of the model, not one
        pipeline stage's.
        """
        places = [self.place(name) for name in names]
        parts = {part for part, _, _ in places}
        unused = []
        for part, lr in self.part_lrs.items():
            covered = [final for p, _, final in places if p == part]
            if not covered:
                unused.append(f'{part}_lr (no trainable parameters)')
            elif lr != 0 and not any(covered):
                unused.append(f'{part}_lr (block_lr_scale freezes all of them)')
        for _, _, scale, label in self.ranges:
            covered = [final for _, l, final in places if l == label]
            if not covered:
                unused.append(f'block_lr_scale {label} (no trainable parameters)')
            elif scale != 0 and not any(covered):
                unused.append(f'block_lr_scale {label} (its parts have lr 0)')
        if unused:
            raise ValueError('These learning rate settings change nothing: ' + ', '.join(unused)
                             + f'. Trainable parts: {", ".join(sorted(parts))}.')
        if not any(final for _, _, final in places):
            raise ValueError('The learning rate settings freeze every trainable parameter: nothing would train.')

    def groups(self, parameters, report=True, where=''):
        """Optimizer param groups, one per (part, block range); a group whose lr is 0 is frozen.

        Each group is named after its part, block range and parameters ('name', which the saved
        optimizer state keeps): a resumed run refuses optimizer state saved for other groups
        (utils/param_groups.py), which torch would otherwise hand out by position.
        """
        grouped = OrderedDict()
        for p in parameters:
            part, label, lr = self.place(p.original_name)
            grouped.setdefault((part, label), (lr, []))[1].append(p)
        param_groups = []
        for (part, label), (lr, params) in grouped.items():
            if lr == 0:
                for p in params:
                    p.requires_grad_(False)
            else:
                digest = hashlib.sha1('\n'.join(p.original_name for p in params).encode()).hexdigest()[:12]
                name = f'{part}' + (f' ({label})' if label else '') + f' #{digest}'
                param_groups.append({'params': params, 'lr': lr, 'name': name})
        if report:
            print(f'MOSS-Image learning rates{where}: ' + ', '.join(
                f'{part}{f" ({label})" if label else ""}: {len(params)} tensors @ {lr:g}'
                + (' (frozen)' if lr == 0 else '') for (part, label), (lr, params) in grouped.items()))
        return param_groups


def read_component(path, stem):
    """State dict and metadata of a diffusers component directory or a single safetensors file.

    A directory holds either `{stem}.safetensors` or shards listed in
    `{stem}.safetensors.index.json`; every shard has to contain exactly the keys the index assigns
    it, so a partly downloaded component fails here instead of loading with missing weights.
    """
    path = Path(path)
    if path.is_file():
        return comfy.utils.load_torch_file(str(path), safe_load=True, return_metadata=True)
    if not path.is_dir():
        raise FileNotFoundError(f'{path} does not exist')
    index = path / f'{stem}.safetensors.index.json'
    single = path / f'{stem}.safetensors'
    if not index.is_file():
        if single.is_file():
            return comfy.utils.load_torch_file(str(single), safe_load=True, return_metadata=True)
        candidates = sorted(path.glob('*.safetensors'))
        if len(candidates) == 1:
            return comfy.utils.load_torch_file(str(candidates[0]), safe_load=True, return_metadata=True)
        raise FileNotFoundError(
            f'{path} has neither {index.name} nor {single.name}'
            + (f', and {len(candidates)} other .safetensors files to choose from' if candidates else ''))
    mapping = json.loads(index.read_text())['weight_map']
    state = {}
    metadata = None
    root = path.resolve()
    for filename in sorted(set(mapping.values())):
        shard = (path / filename).resolve()
        if root not in shard.parents:
            raise ValueError(f'Shard {filename} in {index} points outside {path}')
        values, shard_metadata = comfy.utils.load_torch_file(str(shard), safe_load=True, return_metadata=True)
        expected = {key for key, file in mapping.items() if file == filename}
        if set(values) != expected:
            missing, extra = sorted(expected - set(values)), sorted(set(values) - expected)
            raise ValueError(
                f'{shard} does not match {index.name}: missing {missing[:3]}, unexpected {extra[:3]}. '
                'The download is probably incomplete.')
        state.update(values)
        metadata = metadata or shard_metadata
    return state, metadata


TRANSFORMER_PREFIXES = ('', 'model.diffusion_model.', 'diffusion_model.', 'transformer.')


def _transformer_prefix(state):
    for prefix in TRANSFORMER_PREFIXES:
        if prefix + 'shared_block_modulation.weight' in state:
            return prefix
    return ''


def transformer_state(state, metadata):
    """The transformer's keys without a checkpoint prefix, with old quantization formats converted.

    The prefix is the one under which the transformer's own keys sit, and only keys under it are
    kept, as ComfyUI does: a full checkpoint may carry a VAE or text encoder beside it. Quantized
    layers are found as ComfyUI finds them, whether a checkpoint's quantization metadata names
    them with the prefix or without it.
    """
    prefix = _transformer_prefix(state)
    state, metadata = comfy.utils.convert_old_quants(dict(state), prefix, metadata=metadata)
    if not prefix:
        return split_fused_qkv(state), metadata
    stripped = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    for k, v in state.items():
        if (k.endswith('.comfy_quant') and not k.startswith(prefix)
                and k[:-len('comfy_quant')] + 'weight' in stripped):
            stripped[k] = v
    return split_fused_qkv(stripped), metadata


# Quantization formats whose layers can be cut by output rows: row-major weights with one scale
# per tensor or per row. Block-scaled formats (nvfp4, mxfp8) keep their scales swizzled.
ROW_SPLITTABLE_QUANT_FORMATS = ('float8_e4m3fn', 'float8_e5m2', 'int8_tensorwise')
_FUSED_QKV = re.compile(r'layers\.\d+\.proj\.qkv\.weight')


def split_fused_qkv(state):
    """state with each block's fused proj.qkv cut into proj.q, proj.k and proj.v.

    Comfy-Org/MOSS-Image and ai-toolkit's saves fuse q, k and v into one Linear (rows q, k, v);
    this pipeline builds ComfyUI's model with them apart, so adapters have one layout whatever
    the checkpoint's (ComfyUI maps q/k/v adapters onto a fused file too). Cutting by rows is exact
    for plain weights and for quantized ones with a scale per tensor or per row (int8_tensorwise
    with convrot rotates the input dimension, which q, k and v share).
    """
    fused = sorted(k[:-len('.weight')] for k in state if _FUSED_QKV.fullmatch(k))
    if not fused:
        return state
    state = dict(state)
    for base in fused:
        block = base[:-len('.qkv')]
        both = [f'{block}.{p}.weight' for p in 'qkv' if f'{block}.{p}.weight' in state]
        if both:
            raise ValueError(f'The MOSS-Image checkpoint has both {base}.weight and {both[0]}')
        if (quant := state.get(base + '.comfy_quant')) is not None:
            layout = json.loads(bytes(quant.tolist()).decode('utf-8')).get('format')
            if layout not in ROW_SPLITTABLE_QUANT_FORMATS:
                raise ValueError(
                    f'{base} is quantized as {layout!r}, which cannot be split into q, k and v '
                    f'(only {", ".join(ROW_SPLITTABLE_QUANT_FORMATS)} can). Use an unquantized or '
                    'one of those checkpoints.')
        rows = state[base + '.weight'].shape[0]
        if rows % 3:
            raise ValueError(f'{base}.weight has {rows} rows, not three equal parts q, k and v')
        for key in [k for k in state if k.startswith(base + '.')]:
            value = state.pop(key)
            suffix = key[len(base):]
            if suffix == '.comfy_quant' or value.ndim == 0 or value.shape[0] != rows:
                parts = (value,) * 3  # format description, per-tensor scale
            else:
                parts = value.chunk(3, 0)  # views: load_state_dict copies them into the model
            for name, part in zip('qkv', parts):
                state[f'{block}.{name}{suffix}'] = part
    return state


# The block's fused qkv under PEFT/ComfyUI names (diffusion_model.layers.0.proj.qkv.lora_A.weight)
# and kohya ones (lora_unet_layers_0_proj_qkv.lora_down.weight).
_FUSED_QKV_ADAPTER = re.compile(r'(.*layers[._]\d+[._]proj[._])qkv\.(.+)')


def split_fused_qkv_adapter(sd, source):
    """An adapter for the fused proj.qkv (ai-toolkit's MOSS-Image LoRAs) as one for q, k and v.

    The rows of the fused update B @ A are q, k and v, so each gets A, its third of B and the
    same alpha: exact. A full-weight diff is cut the same way. Other adapter kinds (LoKr, LoHa,
    DoRA) do not split by rows and are refused. A diffusers-style 'transformer.' prefix becomes
    ComfyUI's 'diffusion_model.'.

    Returns the adapter and, for each of its keys, the key of the file it came from.
    """
    out, origin = {}, {}
    for key, value in sd.items():
        name = 'diffusion_model.' + key[len('transformer.'):] if key.startswith('transformer.') else key
        match = _FUSED_QKV_ADAPTER.fullmatch(name)
        if match is None:
            pieces = [(name, value)]
        else:
            head, rest = match.groups()
            if rest in ('lora_A.weight', 'lora_down.weight', 'alpha'):
                parts = (value,) * 3
            elif rest in ('lora_B.weight', 'lora_up.weight', 'diff', 'diff_b'):
                if value.shape[0] % 3:
                    raise ValueError(f'{source}: {key} has {value.shape[0]} rows, not three equal parts')
                parts = value.chunk(3, 0)
            else:
                raise ValueError(
                    f'{source}: {key} adapts the fused proj.qkv in a form that cannot be split into q, k '
                    'and v (only LoRA and full-weight diffs can)')
            pieces = [(f'{head}{p}.{rest}', part) for p, part in zip('qkv', parts)]
        for new, part in pieces:
            if new in out:
                raise ValueError(f'{source}: {key} and {origin[new]} both adapt {new}')
            out[new], origin[new] = part, key
    return out, origin


class _RecordingLogging:
    """The logging module as comfy.lora and comfy.sd see it while an adapter merges.

    They only log the adapter keys they could not place; recording the calls themselves does not
    depend on logger levels, filters or logging.disable.
    """

    MARKERS = ('lora key not loaded: ', 'NOT LOADED ')

    def __init__(self):
        self.keys = []

    def __getattr__(self, name):
        return getattr(logging, name)

    def warning(self, msg, *args, **kwargs):
        text = str(msg) % args if args else str(msg)
        for marker in self.MARKERS:
            if text.startswith(marker):
                self.keys.append(text[len(marker):])
        logging.warning(msg, *args, **kwargs)


def merge_adapter(patcher, adapter_path, weight=1.0):
    """patcher with the adapter file at adapter_path added at strength `weight`; every key must apply."""
    sd = comfy.utils.load_torch_file(str(adapter_path), safe_load=True)
    sd, origin = split_fused_qkv_adapter(sd, adapter_path)
    recorder = _RecordingLogging()
    modules = (comfy.lora, comfy.sd)
    saved = [module.logging for module in modules]
    for module in modules:
        module.logging = recorder
    try:
        patcher, _ = comfy.sd.load_lora_for_models(patcher, None, sd, weight, 0.0)
    finally:
        for module, value in zip(modules, saved):
            module.logging = value
    if recorder.keys:
        keys = sorted({origin.get(key, key) for key in recorder.keys})
        raise ValueError(f'{adapter_path}: {len(keys)} adapter keys match no MOSS-Image weight, e.g. {keys[:3]}')
    return patcher


def transformer_unet_config(state, rope_base=ROPE_BASE):
    """The transformer's diffusers config (MOSSImageTransformer's arguments), read from its weights.

    rope_base is the one argument the weights do not determine; it comes from config.json.
    """
    missing = [key for key in REQUIRED_TRANSFORMER_KEYS if key not in state]
    if missing:
        raise ValueError(f'Not a MOSS-Image transformer checkpoint; missing {missing}')
    dim = state['video_embedder.bias'].shape[0]
    head_dim = state['layers.0.q_norm.weight'].shape[0]
    num_layers = 0
    while f'layers.{num_layers}.proj.q.weight' in state or f'layers.{num_layers}.norm1.weight' in state:
        num_layers += 1
    return {
        'dim': dim,
        'num_heads': dim // head_dim,
        'num_layers': num_layers,
        'ffn_dim': state['layers.0.proj.ffn_up_gate.weight'].shape[0] // 2,
        'latent_channels': state['final_linear_video.weight'].shape[0],
        'text_dim': state['text_embedder.proj.weight'].shape[1],
        'freq_dim': state['time_embedding.0.weight'].shape[1],
        'rope_base': float(rope_base),
    }


def comfy_unet_config(unet_config):
    """ComfyUI's MOSSImage arguments for a transformer of this diffusers config.

    ComfyUI's model has a fixed timestep embedding width and RoPE base, and splits each head's
    rotary dimensions over four axes; a config outside that is refused rather than run wrongly.
    """
    wrong = []
    if unet_config['freq_dim'] != FREQ_DIM:
        wrong.append(f'freq_dim = {unet_config["freq_dim"]} (ComfyUI\'s MOSS-Image uses {FREQ_DIM})')
    if unet_config['rope_base'] != ROPE_BASE:
        wrong.append(f'rope_base = {unet_config["rope_base"]} (ComfyUI\'s MOSS-Image uses {ROPE_BASE:g})')
    dim, heads = unet_config['dim'], unet_config['num_heads']
    if dim % heads or (dim // heads) % 8:
        wrong.append(f'dim = {dim} with num_heads = {heads} (the head size must be a multiple of 8)')
    if wrong:
        raise ValueError('This MOSS-Image transformer cannot run as ComfyUI\'s MOSS-Image: ' + ', '.join(wrong))
    return {
        'image_model': 'moss_image',
        'dim': dim,
        'ffn_dim': unet_config['ffn_dim'],
        'num_heads': heads,
        'num_layers': unet_config['num_layers'],
        'text_dim': unet_config['text_dim'],
        'latent_channels': unet_config['latent_channels'],
        # Always q, k and v apart (split_fused_qkv), so adapters have one layout.
        'fused_qkv': False,
    }


def read_transformer_config(path):
    """config.json of a diffusers transformer directory ({} when there is none).

    Refuses a config.json written for another model.
    """
    config_file = Path(path) / 'config.json'
    if not config_file.is_file():
        return {}
    config = json.loads(config_file.read_text())
    if config.get('_class_name') not in (None, 'MOSSImageTransformer'):
        raise ValueError(f'{config_file} describes a {config.get("_class_name")}, not a MOSS-Image transformer')
    rope_base = config.get('rope_base', ROPE_BASE)
    if not isinstance(rope_base, (int, float)) or isinstance(rope_base, bool) or not rope_base > 0:
        raise ValueError(f'{config_file}: rope_base must be a positive number, got {rope_base!r}')
    return config


def check_declared_config(declared, unet_config, source):
    """A config.json must describe the weights next to it."""
    wrong = [f'{key} = {declared[key]} (the weights say {unet_config[key]})'
             for key in unet_config if key in declared and key != 'rope_base' and declared[key] != unet_config[key]]
    if wrong:
        raise ValueError(f'{source} does not match its weights: ' + ', '.join(wrong))


# Keys of a checkpoint the model does not load: the RoPE frequencies (a derived constant ComfyUI
# recomputes; diffusers keeps it as a buffer) and Comfy-Org's int8 files' attention choice, an
# int8 attention kernel picked for inference. Training runs ComfyUI's regular attention.
_NOT_LOADED = re.compile(r'rope\.bands|.*\.comfy_attention\.config')

# What ComfyUI's checkpoint detection (model_detection) assumes of a MOSS-Image transformer: a
# file of another shape trains here, but ComfyUI's Load Diffusion Model cannot load what it saves.
COMFY_DETECTED = {'head size': 128, 'text_dim': 4096, 'latent_channels': 128}
RELEASED_NUM_LAYERS = 42


def model_keys(comfy_config):
    """The state dict keys ComfyUI's MOSSImage of this config has, built without any memory.

    ComfyUI's mixed-precision operations do not report a quantized layer whose weight is missing
    (nor its bias), so missing keys are found from these rather than from load_state_dict.
    """
    model = comfy.ldm.moss_image.model.MOSSImage(**comfy_config, device='meta', operations=comfy.ops.disable_weight_init)
    return set(model.state_dict())


def warn_about_shape(unet_config, declared, source):
    detected = {'head size': unet_config['dim'] // unet_config['num_heads'],
                'text_dim': unet_config['text_dim'], 'latent_channels': unet_config['latent_channels']}
    odd = [f'{key} = {detected[key]} (ComfyUI expects {value})'
           for key, value in COMFY_DETECTED.items() if detected[key] != value]
    if odd:
        logging.warning(f'{source}: ComfyUI cannot detect a MOSS-Image transformer with '
                        f'{", ".join(odd)}, so its Load Diffusion Model will not load what this run saves')
    # A single file has no record of its block count: the count ends at the first block missing.
    if unet_config['num_layers'] != RELEASED_NUM_LAYERS and 'num_layers' not in declared:
        logging.warning(f'{source} has {unet_config["num_layers"]} blocks; the released MOSS-Image '
                        f'transformers have {RELEASED_NUM_LAYERS}. If this file should have more, it is truncated.')


def load_transformer_patcher(state, metadata, dtype, load_device=None, offload_device=None, declared=None):
    """ModelPatcher for a MOSS-Image transformer state dict.

    comfy.sd.load_diffusion_model_state_dict, with the checkpoint normalised first: any prefix
    removed, a fused proj.qkv split, a diffusers config.json honoured. Comfy quantized checkpoints
    (fp8 scaled, comfy-kitchen formats) go through ComfyUI's own mixed-precision operations, as
    they do in ComfyUI.

    declared is the transformer directory's config.json, if any: checked against the weights,
    and the source of rope_base.
    """
    declared = declared or {}
    state, metadata = transformer_state(state, metadata)
    state = {k: v for k, v in state.items() if not _NOT_LOADED.fullmatch(k)}
    unet_config = transformer_unet_config(state, declared.get('rope_base', ROPE_BASE))
    check_declared_config(declared, unet_config, 'The transformer config.json')
    comfy_config = comfy_unet_config(unet_config)
    missing = sorted(model_keys(comfy_config) - state.keys())
    if missing:
        raise RuntimeError(f'The MOSS-Image checkpoint is missing {len(missing)} weights, e.g. {missing[:5]}')
    warn_about_shape(unet_config, declared, 'The MOSS-Image transformer')
    config = comfy.supported_models.MOSSImage(comfy_config)
    config.quant_config = comfy.utils.detect_layer_quantization(state, '')
    if load_device is None:
        load_device = comfy.model_management.get_torch_device()
    if offload_device is None:
        offload_device = comfy.model_management.unet_offload_device()
    manual_cast = comfy.model_management.unet_manual_cast(
        None if config.quant_config else dtype, load_device, config.supported_inference_dtypes)
    config.set_inference_dtype(dtype, manual_cast, device=load_device)
    model = config.get_model(state)
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device)
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)
    missing, unexpected = model.diffusion_model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f'The MOSS-Image checkpoint is missing {len(missing)} weights, e.g. {missing[:5]}')
    # Quantized layers' scales are consumed by the comfy ops, so anything left over is not the model's
    # (a block past the first one missing, a stray key), quantized or not.
    if unexpected:
        raise RuntimeError(f'Unexpected keys in the MOSS-Image checkpoint, e.g. {unexpected[:5]}')
    return patcher


def default_rope_bands(head_dim, base=ROPE_BASE):
    """The diffusers model's rope.bands buffer: base^(-i / n) for its n = head_dim / 8 bands, in
    fp32 (ComfyUI's EmbedND computes the same frequencies)."""
    num_bands = head_dim // 8
    return 1 / (base ** (torch.arange(num_bands, dtype=torch.float32) / num_bands))


def text_encoder_state(state, vision=False):
    """A Qwen3.5-9B state dict in the layout ComfyUI's Qwen35 expects, without the vision tower unless `vision`.

    Accepted layouts: the MOSS-Image text_encoder folder (transformers Qwen3_5Model:
    language_model.*, visual.*), the full VLM (model.language_model.*, model.visual.*, lm_head.*),
    and ComfyUI's own (model.*).
    """
    state = qwen35_vlm_layout(state)
    detected = comfy.sd.detect_te_model(state)
    if detected != comfy.sd.TEModel.QWEN35_9B:
        raise ValueError(f'MOSS-Image needs a Qwen3.5-9B text encoder; this checkpoint looks like {detected}')
    return qwen35_comfy_layout(state, vision)


def qwen35_vlm_layout(state):
    """Any accepted layout -> the full VLM's (model.language_model.*), which ComfyUI detects."""
    state = comfy.utils.state_dict_prefix_replace(
        state, {'language_model.': 'model.language_model.', 'visual.': 'model.visual.'})
    if 'model.layers.0.linear_attn.A_log' in state and 'model.language_model.layers.0.linear_attn.A_log' not in state:
        state = comfy.utils.state_dict_prefix_replace(state, {'model.': 'model.language_model.'})
        state = comfy.utils.state_dict_prefix_replace(state, {'model.language_model.visual.': 'model.visual.'})
    return state


def qwen35_comfy_layout(state, vision=False):
    """The VLM layout -> what ComfyUI's Qwen35 loads (model.*, and visual.* with vision)."""
    state = comfy.utils.state_dict_prefix_replace(state, {'model.language_model.': 'model.', 'model.visual.': 'visual.'})
    drop = ('lm_head.', 'model.lm_head.', 'mtp.') if vision else ('visual.', 'lm_head.', 'model.lm_head.', 'mtp.')
    return {k: v for k, v in state.items() if not k.startswith(drop)}


class MossImageTokenizer(comfy.sd1_clip.SD1Tokenizer):
    """Tokens of MOSS-Image's chat template, at most MAX_TEXT_TOKENS of them, recording how long
    each prompt was before truncation.

    The same token ids as ComfyUI's MOSSImageTokenizer for any caption that is not itself a chat
    transcript (ComfyUI passes text starting with <|im_start|> through as it is); ComfyUI does not
    truncate, the reference pipeline does (max_sequence_length 4096).
    """

    def __init__(self, embedding_directory=None, tokenizer_data={}):
        def tokenizer(*args, **kwargs):
            return qwen35.Qwen35Tokenizer(*args, **kwargs, embedding_size=TEXT_DIM, embedding_key='qwen35_9b')

        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data,
                         name='qwen35_9b', tokenizer=tokenizer)
        self.last_untruncated_length = None
        self.image_token_id = self.qwen35_9b.tokenizer.get_vocab()['<|image_pad|>']

    def tokenize_with_weights(self, text, return_word_ids=False, images=(), **kwargs):
        """images: the pictures ([1, H, W, 3] in 0..1) the prompt starts with, "Picture 1: ... Picture 2: ...", as the
        Text Encode MOSS-Image Edit node writes them. Each stands in the token list as one entry (ComfyUI's embed dict)
        and counts as the vision tokens it becomes."""
        text = ''.join(PICTURE.format(i + 1) for i in range(len(images))) + text
        # The chat template trims the prompt (render_content(...)|trim, which is str.strip()).
        text = f'<|im_start|>user\n{text.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n'
        tokens = super().tokenize_with_weights(text, return_word_ids=return_word_ids, disable_weights=True, **kwargs)
        row = list(tokens['qwen35_9b'][0])
        # A picture's entry; a caption that spells <|image_pad|> itself comes after them all.
        places = [i for i, item in enumerate(row) if item[0] == self.image_token_id][:len(images)]
        for i, picture in zip(places, images):
            row[i] = ({'type': 'image', 'data': picture, 'original_type': 'image'}, *row[i][1:])
        length, kept = 0, []
        for item in row:
            length += vision_tokens(item[0]['data']) if isinstance(item[0], dict) else 1
            # REFERENCE_IMAGE_LIMIT pictures fit, and they come first: the cut only takes text.
            if length <= MAX_TEXT_TOKENS:
                kept.append(item)
        self.last_untruncated_length = length
        tokens['qwen35_9b'] = [kept]
        return tokens


def vision_tokens(picture):
    """How many tokens Qwen3.5's vision tower makes of a [1, H, W, 3] picture: one per 32 x 32 pixels of the size
    ComfyUI resizes it to."""
    height, width = qwen_vl.smart_resize(picture.shape[1], picture.shape[2], 32, 3136, 12845056)
    return height * width // 32 ** 2


def load_rgb(path):
    """The picture as the dataset decodes every image (convert_to_rgb)."""
    with Image.open(open_media(path)) as image:
        return convert_to_rgb(image)


def to_pixels(image):
    """A PIL image as [H, W, 3] in 0..1."""
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0)


def load_vision_picture(path):
    """[1, H, W, 3] in 0..1: the picture as the node shows it to the text encoder, at VISION_PIXELS of area. The node only
    shrinks, but what it is given was scaled to the area of the image to make first, so a small picture is enlarged."""
    picture = to_pixels(load_rgb(path))[None]
    height, width = picture.shape[1:3]
    scale = math.sqrt(VISION_PIXELS / (height * width))
    size = [max(1, round(side * scale)) for side in (width, height)]
    method = 'area' if scale <= 1 else 'bicubic'
    return comfy.utils.common_upscale(picture.movedim(-1, 1), *size, method, 'disabled').clamp(0, 1).movedim(1, -1)


def token_limit(size_bucket, count, max_tokens):
    """The most tokens each of a sample's `count` references may have, or None where max_reference_tokens (0: none) is far
    enough away. A quarter to spare: rounding its sides can give a reference a few more tokens than the target has."""
    if not max_tokens or count * size_bucket[0] * size_bucket[1] / 256 * 1.25 <= max_tokens:
        return None
    return max_tokens // count


def reference_sizing(max_tokens, count, size_bucket):
    """Names the sizes of a directory's references in its latent caches. max_reference_tokens is in it only where it can
    change one, so that raising it leaves the other caches as they are."""
    return 'target_area_16' + ('' if token_limit(size_bucket, count, max_tokens) is None else f'|max_tokens={max_tokens}')


def scale_to_area(image, pixels, max_tokens=None):
    """A PIL image scaled up or down to `pixels` of area with its own aspect ratio, nothing cropped, its sides rounded
    to multiples of 16 (one latent). max_tokens: a smaller area where that would be more latents than this."""
    if max_tokens is not None:
        pixels = min(pixels, max_tokens * 256)
    scale = math.sqrt(pixels / (image.width * image.height))
    size = tuple(max(16, round(side * scale / 16) * 16) for side in image.size)
    if max_tokens is not None and size[0] * size[1] > max_tokens * 256:
        size = [max(16, int(side * scale / 16) * 16) for side in image.size]
        # A side of one latent was rounded up, so the other has to give.
        longer = size.index(max(size))
        size[longer] = min(size[longer], max_tokens * 256 // size[1 - longer] // 16 * 16)
        size = tuple(size)
    # 8-bit bicubic (antialiased), as the target is resized; PIL and not torch, which can hang in a forked worker.
    return image if size == image.size else image.resize(size, Image.BICUBIC)


class ImagePreprocess(PreprocessMediaFile):
    max_reference_tokens = MAX_REFERENCE_TOKENS

    def preprocess_control(self, path, size_bucket, index=0, count=1, as_uint8=False):
        """[3, H, W] in 0..1: a reference at the pixel area of the target's size bucket (width, height, frames), or smaller
        when the `count` references of its sample would be over max_reference_tokens. The first one too: no reference is
        tied to the target's shape, as in ai-toolkit (match_target_res) and ComfyUI."""
        limit = token_limit(size_bucket, count, self.max_reference_tokens)
        image = scale_to_area(load_rgb(path), size_bucket[0] * size_bucket[1], limit)
        return (torch.from_numpy(np.array(image)) if as_uint8 else to_pixels(image)).movedim(-1, 0)

    def preprocess_controls(self, paths, size_bucket, as_uint8=False):
        """All references of a sample (None: absent), which share the tokens."""
        count = sum(path is not None for path in paths)
        return [None if path is None else self.preprocess_control(path, size_bucket, n, count, as_uint8) for n, path in enumerate(paths)]


def control_key(n):
    """The cache key of reference n (0-based): control_latents, control_latents_2, ..."""
    return 'control_latents' if n == 0 else f'control_latents_{n + 1}'


def reference_caption_dropout(dataset_config, uncond_fraction):
    """The largest caption dropout rate of a dataset's directories with reference images."""
    rates = [d.get('caption_dropout_rate', dataset_config.get('caption_dropout_rate', uncond_fraction))
             for d in dataset_config.get('directory', []) if 'control_path' in d]
    for rate in rates:
        # Read before the dataset checks its own settings.
        validate_caption_dropout_rate(rate)
    return max(rates, default=0)


# model.layout_bbox_space -> the layout caption format (utils/layout_captions.py) it selects.
LAYOUT_BBOX_SPACES = {'as_written': 'moss_image', 'abs_centralized': 'moss_image_centered'}


class Qwen35TextOnly(qwen35.Qwen35):
    """Qwen3.5-9B without the vision tower: MOSS-Image only reads text, and the tower is ~0.9 GB."""
    model_type = 'qwen35_9b'

    def __init__(self, config_dict, dtype, device, operations):
        nn.Module.__init__(self)
        config = qwen35._make_config(self.model_type, config_dict)
        self.num_layers = config.num_hidden_layers
        self.model = qwen35.Qwen35Transformer(config, device=device, dtype=dtype, ops=operations)
        self.mtp = None
        self.visual = None
        self.dtype = dtype

    def preprocess_embed(self, embed, device):
        if embed['type'] == 'image':
            raise ValueError('The MOSS-Image text encoder is loaded without its vision tower')
        return None, None


class Qwen35WithVision(qwen35.Qwen35):
    model_type = 'qwen35_9b'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # [fp8_training] text_encoder: the vision tower keeps its dtype. It is small, and what it gets wrong every
        # caption after it carries.
        self.visual.fp8_keep_dtype = True


class MossImageClipModel(comfy.sd1_clip.SDClipModel):
    def __init__(self, device='cpu', dtype=None, model_options={}, model_class=Qwen35TextOnly):
        super().__init__(
            device=device, dtype=dtype, layer='last', textmodel_json_config={'lm_head': False},
            model_class=model_class, special_tokens={'pad': 248044}, enable_attention_masks=True,
            return_attention_masks=True, model_options=model_options)


class MossImageVisionClipModel(MossImageClipModel):
    def __init__(self, device='cpu', dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, model_options=model_options, model_class=Qwen35WithVision)


def text_encoder_class(dtype_llama=None, llama_quantization_metadata=None, vision=False):
    class MossImageTEModel(comfy.sd1_clip.SD1ClipModel):
        def __init__(self, device='cpu', dtype=None, model_options={}):
            if dtype_llama is not None:
                dtype = dtype_llama
            if llama_quantization_metadata is not None:
                model_options = {**model_options, 'quantization_metadata': llama_quantization_metadata}
            super().__init__(device=device, dtype=dtype, name='qwen35_9b', model_options=model_options,
                             clip_model=MossImageVisionClipModel if vision else MossImageClipModel)
    return MossImageTEModel


def load_text_encoder(path, vision=False):
    """The Qwen3.5-9B at `path` as a ComfyUI CLIP; vision: with its vision tower, for reference images."""
    state, metadata = read_component(path, 'model')
    state, metadata = comfy.utils.convert_old_quants(state, model_prefix='', metadata=metadata)
    state = text_encoder_state(state, vision)
    if vision and not any(key.startswith('visual.') for key in state):
        raise ValueError(f'{path} is a Qwen3.5-9B without its vision tower (no visual.* weights), which reference images '
                         'need: the text encoder looks at them. Set text_encoder_path to a complete one, such as the '
                         'text_encoder folder of MOSS-Image.')
    target = comfy.supported_models_base.ClipTarget(
        MossImageTokenizer, text_encoder_class(**comfy.sd.llama_detect([state]), vision=vision))
    clip = comfy.sd.CLIP(target, tokenizer_data={}, parameters=comfy.utils.calculate_parameters(state),
                         state_dict=[state], model_options={}, disable_dynamic=True)
    if vision:
        # ComfyUI only logs what a text encoder file lacks.
        tower = clip.cond_stage_model.qwen35_9b.transformer.visual
        missing = [name for name, _ in tower.named_parameters() if f'visual.{name}' not in state]
        if missing:
            raise ValueError(f'{path}: {len(missing)} weights of the vision tower are missing, e.g. visual.{missing[0]}')
    return clip


def training_grid(total=NUM_TRAIN_TIMESTEPS, shift=1.0, dtype=torch.float64):
    """Noise levels of the training grid, ascending: sigma_j for j = 1..total.

    The reference scheduler's grid(): linspace(1, shift/(total+shift-1), total), shifted. At
    shift 1 that is j/total, which is written out exactly.
    """
    if shift == 1.0:
        return torch.arange(1, total + 1, dtype=dtype) / total
    lower = shift / (total + shift - 1)
    values = torch.linspace(1, lower, total, dtype=dtype)
    return (shift * values / (1 + (shift - 1) * values)).flip(0)


def inference_sigmas(steps, shift, training_shift=1.0, total=NUM_TRAIN_TIMESTEPS):
    """MOSSImageScheduler.set_timesteps: a shifted schedule snapped to the training grid (fp32)."""
    if steps < 1 or shift <= 0 or training_shift <= 0:
        raise ValueError('Steps and shifts must be positive.')

    def grid(count, s):
        lower = s / (total + s - 1)
        values = torch.linspace(1, lower, count)
        return s * values / (1 + (s - 1) * values)

    sigmas = grid(steps, shift)
    training = grid(total, training_shift).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    return torch.unique_consecutive(training[nearest])


class NoiseLevelSampler:
    """The discrete noise-level distribution of the report's final pretraining interval (eq. 4).

    With Z ~ N(mu, s^2) and S = 1 - sigmoid(Z), level j of the T-point grid has probability
        p_j = (1 - rho) * (F(a j/T) - F(a (j-1)/T)) / F(a) + rho / T,   F(x) = Pr(S <= x),
    i.e. a logit-normal truncated at the cutoff a and stretched over the whole grid, mixed with a
    discrete uniform. timestep_sample_method = 'uniform' is the discrete uniform alone. min_t and
    max_t restrict the support to grid levels inside [min_t, max_t] and renormalise, so the shape
    of the distribution is kept.
    """

    def __init__(self, method, logit_mean, logit_std, sigma_cutoff, uniform_fraction, shift, min_t, max_t,
                 total=NUM_TRAIN_TIMESTEPS):
        if method not in ('logit_normal', 'uniform'):
            raise ValueError(f"timestep_sample_method must be 'logit_normal' or 'uniform', got {method!r}")
        if not logit_std > 0:
            raise ValueError(f'logit_std must be positive, got {logit_std}')
        if not 0 < sigma_cutoff <= 1:
            raise ValueError(f'sigma_cutoff must be in (0, 1], got {sigma_cutoff}')
        if not 0 <= uniform_fraction <= 1:
            raise ValueError(f'uniform_fraction must be in [0, 1], got {uniform_fraction}')
        if not shift > 0:
            raise ValueError(f'shift must be positive, got {shift}')
        if not 0 <= min_t <= max_t <= 1:
            raise ValueError(f'Need 0 <= min_t <= max_t <= 1, got min_t={min_t}, max_t={max_t}')
        self.sigmas = training_grid(total, shift)
        if method == 'uniform':
            p = torch.full((total,), 1.0 / total, dtype=torch.float64)
        else:
            edges = sigma_cutoff * torch.arange(total + 1, dtype=torch.float64) / total
            with torch.no_grad():
                # erfc rather than 1 - ndtr, which rounds to 0 far out in the tail
                cdf = 0.5 * torch.special.erfc((torch.log((1 - edges) / edges) - logit_mean) / (logit_std * math.sqrt(2)))
            if not cdf[-1] > 0:
                raise ValueError(f'logit_mean = {logit_mean} puts no probability below sigma_cutoff = {sigma_cutoff}')
            p = (cdf[1:] - cdf[:-1]) / cdf[-1]
            p = (1 - uniform_fraction) * p + uniform_fraction / total
        keep = (self.sigmas >= min_t - 1e-12) & (self.sigmas <= max_t + 1e-12)
        if not keep.any():
            raise ValueError(f'min_t={min_t}, max_t={max_t} leave no noise level of the training grid')
        p = torch.where(keep, p, torch.zeros_like(p))
        if p.sum() <= 0:
            raise ValueError(f'min_t={min_t}, max_t={max_t} only keep noise levels of probability zero')
        self.probabilities = p / p.sum()
        self.cdf = torch.cumsum(self.probabilities, 0)
        self.last = int(torch.nonzero(self.probabilities > 0).max())

    def sample(self, bs, quantile=None, generator=None):
        if quantile is not None:
            u = torch.full((bs,), float(quantile), dtype=torch.float64)
        else:
            u = torch.rand(bs, dtype=torch.float64, generator=generator)
        # right=True: u lands in the bin whose cdf interval [cdf[i-1], cdf[i]) contains it, which
        # skips the empty bins min_t / max_t created.
        idx = torch.searchsorted(self.cdf, u, right=True).clamp(max=self.last)
        return self.sigmas[idx].float()


class GivenNoiseLevel:
    """In the place of a NoiseLevelSampler while previews are made: the quantile is the noise level."""

    def sample(self, bs, quantile):
        return torch.full((bs,), float(quantile))


CLEAN_END_SIGMA = 0.5


def clean_end_share(sampler):
    """Percent of training steps at the clean end of the noise range (sigma below 0.5)."""
    return 100.0 * float(sampler.probabilities[sampler.sigmas < CLEAN_END_SIGMA].sum())


def logit_mean_for_clean_end_share(share, logit_std, sigma_cutoff, uniform_fraction, shift, min_t, max_t):
    """The logit_mean that puts `share` percent of training steps below sigma 0.5, everything else
    of the sampler (spread, cutoff, uniform part, shift, min_t / max_t) as configured.

    Fizgig's "clean-end share" for MOSS-Image: the reference's logit_mean -1.09 puts about 11% of
    steps there, which Fizgig found too few for likeness. The share rises with logit_mean, so a
    bisection finds it."""
    grid = training_grid(NUM_TRAIN_TIMESTEPS, shift)
    kept = grid[(grid >= min_t - 1e-12) & (grid <= max_t + 1e-12)]
    if not (kept < CLEAN_END_SIGMA).any() or (kept < CLEAN_END_SIGMA).all():
        raise ValueError(f'clean_end_share needs noise levels both below and above sigma {CLEAN_END_SIGMA}; '
                         f'min_t = {min_t}, max_t = {max_t} (shift {shift}) keep only one side')

    def share_at(mu):
        try:
            return clean_end_share(NoiseLevelSampler('logit_normal', mu, logit_std, sigma_cutoff, uniform_fraction,
                                                     shift, min_t, max_t))
        except ValueError:
            # A logit_mean so far out that nothing it gives lies below sigma_cutoff (or in
            # [min_t, max_t]) in floating point.
            return None

    lo, hi = -12.0, 12.0
    while share_at(lo) is None and lo < hi:
        lo += 0.25
    while share_at(hi) is None and hi > lo:
        hi -= 0.25
    low, high = share_at(lo), share_at(hi)
    if low is None or not low < share < high:
        low, high = (0.0, 0.0) if low is None else (low, high)
        raise ValueError(f'clean_end_share = {share}: with these noise settings the share of steps below sigma '
                         f'{CLEAN_END_SIGMA} can only be set between {low:.2f} and {high:.2f} percent')
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if share_at(mid) < share:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    got = share_at(mu)
    if got is None or abs(got - share) > 0.01:
        raise ValueError(f'clean_end_share = {share}: no logit_mean gives that share with these noise settings')
    return mu


def parse_clean_end_schedule(value, refresh_every):
    """clean_end_share as (epoch, share) points: a number is one share for the whole run; a list of
    [epoch, share] pairs holds the first share up to its epoch, runs in a straight line between
    points and holds the last share after. refresh_every = R puts every R-th epoch after the last
    point back at the first share. Fizgig's "Slide 60:7:30:15:2" is [[7, 60], [15, 30]] with
    refresh_every = 2."""
    def check_share(share):
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 100:
            raise ValueError(f'clean_end_share is a percentage between 0 and 100, got {share!r}')
        return float(share)

    if isinstance(value, (list, tuple)):
        points = []
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f'clean_end_share takes [epoch, share] pairs, got {point!r}')
            epoch, share = point
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
                raise ValueError(f'clean_end_share epochs are whole numbers from 1, got {epoch!r}')
            if points and epoch <= points[-1][0]:
                raise ValueError(f'clean_end_share epochs must increase, got {epoch} after {points[-1][0]}')
            points.append((epoch, check_share(share)))
        if not points:
            raise ValueError('clean_end_share is an empty list')
    else:
        if refresh_every is not None:
            raise ValueError('clean_end_share_refresh_every needs clean_end_share as a list of [epoch, share] points')
        points = [(1, check_share(value))]
    if refresh_every is not None and (isinstance(refresh_every, bool) or not isinstance(refresh_every, int)
                                      or refresh_every < 1):
        raise ValueError(f'clean_end_share_refresh_every is a whole number of epochs from 1, got {refresh_every!r}')
    return points, refresh_every


def clean_end_share_at(points, refresh_every, epoch):
    last_epoch, last_share = points[-1]
    if epoch >= last_epoch:
        if refresh_every and epoch > last_epoch and (epoch - last_epoch) % refresh_every == 0:
            return points[0][1]
        return last_share
    if epoch <= points[0][0]:
        return points[0][1]
    for (e0, s0), (e1, s1) in zip(points, points[1:]):
        if e0 <= epoch <= e1:
            return s0 + (s1 - s0) * (epoch - e0) / (e1 - e0)


class LayerState:
    """What every pipeline layer shares and is not a module: the compute dtype, the layers to skip
    while sampling, and a few RoPE tables (they depend only on the image grid and text length).

    rope is the model's rope method; its fp32 tables stay fp32, as in ComfyUI's forward.
    """

    def __init__(self, rope, compute_dtype, fold=None, same_calls=False):
        self.rope_fn = rope
        # [zero] stage = 3 gathers a block's weights at each call, a collective: the data-parallel ranks must call it
        # equally often. The number of groups differs from rank to rank, so there they agree on one (agreed_calls, with
        # [model] packed_attention) or every sample is a call of its own (without it).
        self.same_calls = same_calls
        self.compute_dtype = compute_dtype
        # fp16_fix = 'online': the factor c the residual stream is carried at (see fold_stream), else None.
        self.fold = fold
        self.skip_layers = frozenset()
        # True while sample() runs: the stream penalties are for training batches only.
        self.sampling = False
        # utils.stream_loss.StreamLayout when [model.stream_loss] has an active term, else None.
        self.stream = None
        # While sample() runs with reference images: {block: their keys and values}, computed at the first step (the
        # references see neither the noise level nor the prompt). None in training.
        self.reference_cache = None
        self._rope = OrderedDict()
        self._rope_tables = ROPE_TABLES
        self._padded = OrderedDict()
        self._padded_tables = 2
        self._numbers = TensorCache()

    def numbers(self, tensor):
        """The values of a tensor the layers pass on (lengths, sizes), read back from the GPU once per batch."""
        return self._numbers.get(tensor, 'numbers', tensor.tolist)

    def agreed_calls(self, lengths, reference_sizes, image_tokens, device):
        """[zero] stage = 3 with [model] packed_attention: the calls of each block every rank makes for its batch, the most
        any of them needs to stay within MAX_PADDING; None elsewhere. A collective, once per forward."""
        if not self.same_calls or not attention.packed_active():
            return None
        calls = len(_groups(lengths, reference_sizes, image_tokens, packed=True))
        # Each group also runs its references through the block: as many groups as there are samples with some.
        possible = sum(any(h * w for h, w in sample) for sample in reference_sizes) if reference_sizes else len(lengths)
        if torch.distributed.is_initialized():
            both = torch.tensor([calls, -possible], device=device)
            torch.distributed.all_reduce(both, torch.distributed.ReduceOp.MAX)
            calls, possible = both[0].item(), -both[1].item()
        return max(1, min(calls, possible))

    def groups(self, lengths, reference_sizes, image_tokens, calls=None):
        """The _Group list one call of a block each serves; keeps their tables from layer to layer."""
        groups = _groups(lengths, reference_sizes, image_tokens, self.same_calls, attention.packed_active(), calls)
        self._rope_tables = max(ROPE_TABLES, 2 * len(groups))
        self._padded_tables = max(2, len(groups))
        return groups

    def tables(self, group, height, width, device, dtype):
        """The positions and masks of `group` (_Tables)."""
        if group.uniform:
            n, shapes = group.lengths[0], group.shapes[0]
            return _Tables(self.main_rope(height, width, n, device, bool(shapes)),
                           self.rope(0, 0, 0, device, ref_shapes=shapes) if shapes else None)
        key = (height, width, str(device), dtype, tuple(group.lengths), tuple(group.shapes))
        if key not in self._padded:
            with torch.no_grad():
                self._padded[key] = self._padded_table(group, height, width, device, dtype)
            while len(self._padded) > self._padded_tables:
                self._padded.popitem(last=False)
        return self._padded[key]

    def _padded_table(self, group, height, width, device, dtype):
        """Every sample keeps the positions it has alone; those of its padding are read by nobody."""
        memo = {}

        def rope(*args):
            if args not in memo:
                h, w, n, offset, shapes = args
                memo[args] = self.rope_fn(h, w, n, device, {}, shapes, offset)
            return memo[args]

        def stacked(tables):
            total = max(t.shape[1] for t in tables)
            return torch.cat([torch.cat((t, t[:, :1].expand(-1, total - t.shape[1], *t.shape[2:])), 1) for t in tables])

        def kept(counts):
            total = max(counts)
            return None if min(counts) == total else (
                torch.arange(total, device=device)[None] < torch.tensor(counts, device=device)[:, None])

        def key_mask(keep):
            # Additive: ComfyUI's sub-quadratic attention adds whatever mask it gets, so a boolean one hides nothing there.
            if keep is None:
                return None
            return torch.zeros_like(keep, dtype=dtype).masked_fill_(~keep, -torch.finfo(dtype).max)[:, None, None]

        hw = height * width
        text = kept(group.lengths)
        tokens = [_tokens(shapes) for shapes in group.shapes]
        main = [rope(height, width, n, -n if shapes else 0, ()) for n, shapes in zip(group.lengths, group.shapes)]
        tables = _Tables(main[0] if len(set(zip(group.lengths, map(bool, group.shapes)))) == 1 else stacked(main))
        if text is not None:
            tables.valid = F.pad(text, (hw, 0), value=True)
            tables.text_mask = key_mask(text)
        keys = tables.valid
        if any(tokens):
            with_references = [shapes for shapes in group.shapes if shapes]
            ropes = [rope(0, 0, 0, 0, shapes) for shapes in with_references]
            tables.reference_pe = ropes[0] if len(set(with_references)) == 1 else stacked(ropes)
            tables.reference_valid = kept([n for n in tokens if n])
            tables.reference_mask = key_mask(tables.reference_valid)
            here = kept(tokens)
            if here is not None or keys is not None:
                everything = torch.ones(1, 1, dtype=torch.bool, device=device)
                keys = torch.cat((
                    keys if keys is not None else everything.expand(len(tokens), hw + group.length),
                    here if here is not None else everything.expand(len(tokens), max(tokens))), 1)
        tables.mask = key_mask(keys)
        return tables

    def rope(self, height, width, text_length, device, f_offset=0, ref_shapes=()):
        key = (height, width, text_length, str(device), f_offset, ref_shapes)
        if key not in self._rope:
            with torch.no_grad():
                table = self.rope_fn(height, width, text_length, device, {}, ref_shapes, f_offset)
            self._rope[key] = table
            while len(self._rope) > self._rope_tables:
                self._rope.popitem(last=False)
        return self._rope[key]

    def main_rope(self, height, width, text_length, device, has_references):
        """The positions of the image and text tokens. With references the text sits at f = -n..-1 and the image at
        f = 0, where the references are (ComfyUI's index_timestep_zero_isolated)."""
        return self.rope(height, width, text_length, device, -text_length if has_references else 0)


def fold_stream(model, c):
    """Carry the residual stream of `model` (a MOSSImage) at c times its size, so a float16 stream stays in range.

    Every reader of the stream is an RMSNorm, which does not see the scale of its input except through its
    eps: rms(c x) with eps c^2 eps equals rms(x) with eps. The layers multiply what the embedders write by c
    and the gates of the attention and FFN writes by c (LayerState.fold), and this scales the eps of the 84
    block norms and the final norm by c^2, which leaves every output as it was while the stream is c times
    smaller. The weights are not touched, so no gradient or update changes size (KohakuMoss's FP16_FIX
    'online'). Done once per model.
    """
    if getattr(model, '_stream_fold', None) is not None:
        raise RuntimeError('This MOSS-Image model is already folded')
    for norm in [*(n for block in model.layers for n in (block.norm1, block.norm2)), model.final_norm_video]:
        norm.eps = norm.eps * c * c
    model._stream_fold = c


class MossImagePipeline(ComfyPipeline):
    encodes_text_on_the_fly = True
    name = 'moss_image'
    turbo_head = ('final_linear_video', None)
    turbo_head_unfold = 2
    checkpointable_layers = ['InitialLayer', 'TransformerLayer']
    # The on-the-fly text encoder is not a pipeline layer's submodule and ComfyUI moves it itself,
    # so block swap's no-op PipelineModule.to does not strand it on the CPU.
    block_swap_supports_uncached_text_embeddings = True
    # TextEncoderLayer (no parameters) was put in front of the layers after the first MOSS-Image
    # checkpoints were saved; train.py loads those one layer shifted.
    checkpoint_layers_added_in_front = 1
    adapter_target_modules = ['Block']
    keep_in_high_precision = KEEP_IN_HIGH_PRECISION
    spatial_compression = 16
    channels = LATENT_CHANNELS
    pixels_round_to_multiple = 16
    vae_config_keys = ('diffusers_path', 'vae_path')
    # Encoded in float16 unless vae_dtype says otherwise (see vae_dtype in the docs); caches made
    # before the option were float32, so float32 adds nothing to the cache identity.
    default_vae_dtype = 'float16'
    vae_float32_is_default = True
    # JSON layout captions in MOSS-Image's prompt schema get their boxes rewritten per bucket:
    # see utils/layout_captions.py.
    layout_caption_format = 'moss_image'
    # utils.distillation.DistillConfig when [teacher] has a loss_weight, else None.
    distill = None
    # The frozen starting model of a full fine-tune's [teacher] without path, copied by load_diffusion_model.
    teacher_snapshot = None
    # utils.loss_scale.LossScaler when compute_dtype is float16 (train.py sets it), else None.
    loss_scaler = None
    # The factor the residual stream is carried at with fp16_fix = 'online', else None (fold_stream).
    fp16_fold = None
    # Reference images: how many a sample may have ([model] max_reference_images) and the latents they become.
    max_control_images = COMFY_REFERENCE_IMAGES
    vae_latent_keys = ('latents', *map(control_key, range(COMFY_REFERENCE_IMAGES)))
    optional_control_images = True
    max_reference_tokens = MAX_REFERENCE_TOKENS
    # A dropped caption keeps its pictures: ComfyUI's node builds the negative prompt with them too.
    keeps_references_on_caption_dropout = True
    # Set by prepare_for_datasets: whether a dataset of the run has reference images, and whether one drops captions.
    has_references = False
    # The packed sample_reference_images while sample() runs.
    sample_reference_tokens = ()
    drops_reference_captions = False

    def __init__(self, config):
        # ComfyPipeline.__init__ is not called: it expects `vae` and `text_encoders` entries, and
        # CommonPipeline.__init__ builds a CUDA scheduler this model does not use.
        self.config = config
        self.model_config = config['model']
        self.dtype = _dtype(self.model_config.get('dtype', 'bfloat16'), 'dtype')
        self.model_config['dtype'] = self.dtype
        self._check_precision()
        self._check_keys()
        # Residual-stream penalties (utils/stream_loss.py): None unless a term has a weight.
        self.stream_spec = parse_stream_loss(self.model_config)
        if self.stream_spec is not None and config.get('compile'):
            raise ValueError('[model.stream_loss] does not work with compile = true: the penalty taps the '
                             'blocks with forward hooks and carries its numbers through the pipeline layers. '
                             'Set compile = false, or remove stream_loss.')
        self.stream_metrics = None
        self.distill = parse_distill_config(config)
        if self.distill is not None and is_main_process():
            for message in distill_warnings(self.distill, config):
                print(f'WARNING: {message}')
        self.training_step = 1
        self.cache_text_embeddings = self.model_config['cache_text_embeddings']
        self.tokenizer = None
        self.overflow_warned = set()
        self.learning_rates = LearningRates(self.model_config, config.get('optimizer', {}))
        if self.learning_rates.active and 'force_constant_lr' in config:
            raise ValueError('force_constant_lr sets every parameter to one learning rate, so the <part>_lr keys '
                             'and block_lr_scale would do nothing: remove them, or force_constant_lr')
        self.latent_format = comfy.latent_formats.Flux2()
        self.text_dim = TEXT_DIM
        self.vae_dtypes

        self.transformer_path = self._component('transformer_path', 'transformer')
        self.vae_path = self._component('vae_path', 'vae')
        self.text_encoder_path = self._component('text_encoder_path', 'text_encoder')
        self.resolve_teacher_adapters()
        if self.model_config.get('diffusers_path') and is_main_process():
            print(f'MOSS-Image: transformer from {self.transformer_path}, text encoder from '
                  f'{self.text_encoder_path}, VAE from {self.vae_path}')

        if adapter_targets := self.model_config.get('adapter_target_modules', None):
            self.adapter_target_modules = list(adapter_targets)
        self.on_caption_overflow = self.model_config.get('on_caption_overflow', 'warn')
        if self.on_caption_overflow not in ('warn', 'silent', 'error'):
            raise ValueError(f"on_caption_overflow must be 'warn', 'silent' or 'error', got {self.on_caption_overflow!r}")

        self.noise_settings = {key: self.model_config.get(key, default) for key, default in NOISE_DEFAULTS.items()}
        self.clean_end_schedule = None
        self.clean_end_samplers = {}
        self.training_epoch = 1
        if 'clean_end_share' in self.model_config:
            self.clean_end_schedule = parse_clean_end_schedule(
                self.model_config['clean_end_share'], self.model_config.get('clean_end_share_refresh_every'))
            # Every share of the schedule lies between those of its points.
            for _, share in self.clean_end_schedule[0]:
                self.clean_end_sampler(share)
            # Eval losses stay comparable from epoch to epoch: eval runs at the share the schedule
            # settles on.
            self.noise_sampler = self.clean_end_sampler(self.clean_end_schedule[0][-1][1])
        else:
            noise = self.noise_settings
            self.noise_sampler = NoiseLevelSampler(
                noise['timestep_sample_method'], float(noise['logit_mean']), float(noise['logit_std']),
                float(noise['sigma_cutoff']), float(noise['uniform_fraction']), float(noise['shift']),
                float(noise['min_t']), float(noise['max_t']))
        if is_main_process():
            share = clean_end_share(self.noise_sampler)
            if self.clean_end_schedule is not None and (len(self.clean_end_schedule[0]) > 1 or self.clean_end_schedule[1]):
                first = clean_end_share_at(*self.clean_end_schedule, 1)
                print(f'MOSS-Image: {first:.1f}% of training steps below sigma {CLEAN_END_SIGMA} in epoch 1, following '
                      f'the clean_end_share schedule; eval at {share:.1f}%')
            else:
                print(f'MOSS-Image: {share:.1f}% of training steps below sigma {CLEAN_END_SIGMA}')

        self.vae = ModelWrapper(lambda: self.load_vae(self.vae_dtypes.encode))
        # The vision tower (~0.9 GB) only where a reference image is looked at (see prepare_sample_test).
        self.text_encoders = [ModelWrapper(lambda: load_text_encoder(self.text_encoder_path, vision=self.has_references))]
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.diffusion_model = None
        self.layer_state = None
        self.conds = self.unconds = None

    @property
    def control_sizing(self):
        """The latent cache of a directory with references records how they are sized."""
        return partial(reference_sizing, self.max_reference_tokens)

    def prepare_for_datasets(self, dataset_configs):
        """Told the run's dataset configs (training and eval) by train.py, before anything reads them. With reference
        images and captions encoded during training, the captions of every batch are encoded where the batch is
        loaded (utils/text_encoding.py), as other models do: pictures cannot travel to TextEncoderLayer as token ids can."""
        self.has_references = any('control_path' in directory for config in dataset_configs
                                  for directory in config.get('directory', []))
        # [rl] compares an image with what the model makes of the pictures alone.
        self.drops_reference_captions = 'rl' in self.config or 'turbo' in self.config or any(
            reference_caption_dropout(config, self.config.get('uncond_fraction', 0)) > 0 for config in dataset_configs)
        self.encodes_text_on_the_fly = not self.has_references
        if not self.has_references and not self.sample_references():
            for key in ('max_reference_images', 'max_reference_tokens'):
                if key in self.model_config:
                    warn_ignored(f'[model] {key} is ignored: no dataset directory has a control_path.')
        training = dataset_configs[0].get('directory', [])
        with_references = ['control_path' in directory for directory in training]
        if self.distill is not None and self.distill.references:
            if not any(with_references):
                warn_ignored('[teacher] references is ignored: no directory of the training dataset has a control_path.')
            elif self.distill.path is None and not self.distill.merge_adapters and is_main_process():
                print('[teacher] references = true, and the teacher is the model this run starts from: it has to be one '
                      'that was trained with reference images. The released MOSS-Image was not, and would teach the '
                      'student to ignore them.')
        elif self.distill is not None and training and all(with_references):
            warn_ignored('[teacher] is ignored: every directory of the training dataset has reference images, and the '
                         'teacher term is only for text-to-image batches (the released model cannot follow references). '
                         'Set [teacher] references = true if the teacher was trained with them.')
            self.distill = None
        if self.has_references and is_main_process():
            print('MOSS-Image: training with reference images; the text encoder is loaded with its vision tower')

    def layer_encodes_text(self):
        """Whether TextEncoderLayer, the first pipeline layer, encodes the captions."""
        return not self.cache_text_embeddings and not self.has_references

    def sample_references(self):
        return self.model_config.get('sample_reference_images', [])

    def clean_end_sampler(self, share):
        share = round(float(share), 6)
        if share not in self.clean_end_samplers:
            noise = self.noise_settings
            mu = logit_mean_for_clean_end_share(
                share, float(noise['logit_std']), float(noise['sigma_cutoff']), float(noise['uniform_fraction']),
                float(noise['shift']), float(noise['min_t']), float(noise['max_t']))
            self.clean_end_samplers[share] = NoiseLevelSampler(
                'logit_normal', mu, float(noise['logit_std']), float(noise['sigma_cutoff']),
                float(noise['uniform_fraction']), float(noise['shift']), float(noise['min_t']), float(noise['max_t']))
        return self.clean_end_samplers[share]

    def set_training_epoch(self, epoch):
        """Called by the training dataloader before each batch it prepares."""
        if self.clean_end_schedule is not None and epoch != self.training_epoch and is_main_process():
            before, after = (clean_end_share_at(*self.clean_end_schedule, e) for e in (self.training_epoch, epoch))
            if round(before, 6) != round(after, 6):
                print(f'MOSS-Image: epoch {epoch}, {after:.1f}% of training steps below sigma {CLEAN_END_SIGMA}')
        self.training_epoch = epoch

    def set_training_step(self, step):
        """Called by train.py on every rank before each optimizer step (1-based); the write term's
        hinge share depends on it."""
        self.training_step = step

    def training_noise_sampler(self):
        if self.clean_end_schedule is None:
            return self.noise_sampler
        return self.clean_end_sampler(clean_end_share_at(*self.clean_end_schedule, self.training_epoch))

    def _check_keys(self):
        mc = self.model_config
        refused = {
            'flux_shift': 'MOSS-Image trains at a fixed shift; set shift instead',
            'sigmoid_scale': 'logit_std sets the spread of the logit-normal noise sampler',
            'vae': 'use vae_path (or diffusers_path)',
            'text_encoders': 'use text_encoder_path (or diffusers_path)',
            'diffusion_model': 'use transformer_path (or diffusers_path)',
            'llm_path': 'use text_encoder_path (or diffusers_path)',
            'text_encoder_fp8': 'a quantized text encoder is loaded from its own file (text_encoder_path)',
            'transformer_dtype': 'use diffusion_model_dtype',
        }
        bad = [key for key in refused if key in mc]
        if bad:
            raise ValueError('Config keys not used by MOSS-Image: '
                             + '; '.join(f'{key} ({refused[key]})' for key in bad))
        lr_keys = {f'{part}_lr' for part in LR_PARTS} | {'block_lr_scale'}
        unknown = sorted(key for key in mc if (key.endswith('_lr') or 'block_lr' in key) and key not in lr_keys)
        if unknown:
            raise ValueError(f'Learning rate keys not used by MOSS-Image: {", ".join(unknown)}. Its learning rate '
                             f'keys are {", ".join(sorted(lr_keys))}.')
        # On the fly by default: a cached embedding is ~8 KB per token, terabytes for a large
        # dataset. train.py reads the key with a default of true, so the default is written in.
        cache = mc.setdefault('cache_text_embeddings', False)
        if not isinstance(cache, bool):
            raise ValueError(f'cache_text_embeddings must be true or false, got {cache!r}')
        # Layout captions written with boxes normalized to 0..1000 stay so ('as_written') or become
        # centred pixel boxes of the bucket: see utils/layout_captions.py.
        space = mc.get('layout_bbox_space', 'as_written')
        if space not in LAYOUT_BBOX_SPACES:
            raise ValueError(f'layout_bbox_space must be one of {", ".join(LAYOUT_BBOX_SPACES)}, got {space!r}')
        self.layout_caption_format = LAYOUT_BBOX_SPACES[space]
        count = mc.get('max_reference_images', COMFY_REFERENCE_IMAGES)
        if type(count) is not int or not 1 <= count <= REFERENCE_IMAGE_LIMIT:
            raise ValueError(f'max_reference_images must be a whole number from 1 to {REFERENCE_IMAGE_LIMIT} (more pictures '
                             f"would fill the text encoder's {MAX_TEXT_TOKENS} tokens), got {count!r}")
        if count > COMFY_REFERENCE_IMAGES:
            warn_ignored(f"max_reference_images = {count}: ComfyUI's Text Encode MOSS-Image Edit node takes "
                         f'{COMFY_REFERENCE_IMAGES} images at most (image_0 .. image_9), so the pictures after them can be '
                         'trained on but not given to that node.')
        self.max_control_images = count
        self.vae_latent_keys = ('latents', *map(control_key, range(count)))
        tokens = mc.get('max_reference_tokens', MAX_REFERENCE_TOKENS)
        if type(tokens) is not int or tokens < 0 or 0 < tokens < REFERENCE_IMAGE_LIMIT:
            raise ValueError(f'max_reference_tokens must be a whole number of at least {REFERENCE_IMAGE_LIMIT}, or 0 for no limit, '
                             f'got {tokens!r}')
        self.max_reference_tokens = tokens
        references = mc.get('sample_reference_images', [])
        if not isinstance(references, list) or not all(isinstance(path, str) for path in references) or len(references) > count:
            raise ValueError(f'sample_reference_images must be a list of at most {count} image paths (max_reference_images), '
                             f'got {references!r}')
        if missing := [path for path in references if not os.path.isfile(path)]:
            warn_ignored(f'sample_reference_images: no such file: {", ".join(missing)}. Training does not read them, but '
                         '--test_sample will fail.')
        if mc.get('timestep_sample_method', NOISE_DEFAULTS['timestep_sample_method']) == 'uniform':
            unused = [key for key in ('logit_mean', 'logit_std', 'sigma_cutoff', 'uniform_fraction', 'clean_end_share',
                                      'clean_end_share_refresh_every') if key in mc]
            if unused:
                warn_ignored(f"[model] {', '.join(unused)} are ignored: they only apply to timestep_sample_method = "
                             "'logit_normal'.")
                for key in unused:
                    del mc[key]
        if 'clean_end_share' in mc:
            if 'logit_mean' in mc:
                raise ValueError('clean_end_share sets logit_mean: remove one of them')
        elif 'clean_end_share_refresh_every' in mc:
            raise ValueError('clean_end_share_refresh_every needs clean_end_share as a list of [epoch, share] points')
        if (dmd := mc.get('diffusion_model_dtype')) is not None:
            dmd = _dtype(dmd, 'diffusion_model_dtype')
            mc['diffusion_model_dtype'] = dmd
            if dmd.itemsize == 1 and 'adapter' not in self.config:
                raise ValueError('diffusion_model_dtype is fp8, which needs an [adapter]: a full fine-tune '
                                 'cannot update fp8 weights.')

    def _check_precision(self):
        """dtype is how the weights are stored, compute_dtype what the layers compute in (default: dtype).
        compute_dtype = 'float16' also takes a loss scale (utils/loss_scale.py, set by train.py) and
        optionally fp16_fix = 'online' (fold_stream) for weights whose residual stream passes float16's range."""
        mc = self.model_config
        raw = mc.get('compute_dtype')
        self.compute_dtype = _dtype(raw, 'compute_dtype') if raw is not None else self.dtype
        mc['compute_dtype'] = self.compute_dtype
        if self.compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError('MOSS-Image computes in bfloat16, float16 or float32; set compute_dtype to one of them')
        fp16 = self.compute_dtype == torch.float16
        adapter = 'adapter' in self.config
        if self.dtype == torch.float16:
            if not fp16 or not adapter:
                raise ValueError("dtype = 'float16' stores the weights in float16, which holds the small updates of "
                                 "a full fine-tune badly: use dtype = 'float32' (or 'bfloat16') with "
                                 "compute_dtype = 'float16'. float16 storage is for an [adapter] over a frozen base.")
        elif self.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError('MOSS-Image stores its weights in bfloat16 or float32 (or float16 for an adapter over '
                             'a float16-compute base); set dtype to one of them')
        fix = mc.get('fp16_fix', 'none')
        if fix not in ('none', 'online'):
            raise ValueError(f"fp16_fix must be 'none' or 'online', got {fix!r}")
        if fix == 'none' and 'fp16_fix_scale' in mc:
            warn_ignored("fp16_fix_scale is ignored: it applies with fp16_fix = 'online'")
            del mc['fp16_fix_scale']
        self.fp16_fold = None
        if fix == 'online' and not fp16:
            warn_ignored("fp16_fix = 'online' is ignored: it applies with compute_dtype = 'float16' (it keeps "
                         "the residual stream inside float16's range)")
            mc['fp16_fix'] = fix = 'none'
            mc.pop('fp16_fix_scale', None)
        if fix == 'online':
            scale = mc.setdefault('fp16_fix_scale', 1 / 16)
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0 < scale <= 1:
                raise ValueError(f'fp16_fix_scale must be a number in (0, 1], got {scale!r}')
            self.fp16_fold = float(scale)
        if fp16:
            if 'fp8_training' in self.config:
                raise ValueError('[fp8_training] is not supported with compute_dtype = "float16" (not tested with '
                                 'the loss scale); compute in bfloat16 for fp8 training.')
            if fix == 'none' and is_main_process():
                print('MOSS-Image: compute_dtype float16 without fp16_fix. That is right for weights whose residual '
                      'stream stays below 65504 (a healed model such as MOSS-Image-heal); the Base and SFT weights '
                      "peak near 62k and need fp16_fix = 'online'. A step whose gradient overflows is skipped "
                      '(train/loss_scale_overflows).')

    def _component(self, key, subfolder):
        if path := self.model_config.get(key):
            return str(path)
        root = self.model_config.get('diffusers_path')
        if not root:
            raise ValueError(f'Set diffusers_path, or {key} for the {subfolder}')
        path = Path(root) / subfolder
        if not path.is_dir():
            raise FileNotFoundError(f'{path} does not exist. Set {key} if the {subfolder} lives elsewhere.')
        return str(path)

    def load_vae(self, dtype):
        vae = comfy.sd.VAE(sd=read_component(self.vae_path, 'diffusion_pytorch_model')[0], dtype=dtype)
        vae.throw_exception_if_invalid()
        return vae

    def text_encoder_control_cache_key(self, i):
        """What a directory with reference images adds to text_encoder_cache_key; the caches of the others keep theirs."""
        return f'pictures-v2|{VISION_PIXELS}' + ('|empty-prompt' if self.drops_reference_captions else '')

    def text_encoder_cache_key(self, i):
        return f'moss_image|{self.text_encoder_path}|qwen35_9b|last|{MAX_TEXT_TOKENS}|trimmed-v1|prompt-strip-v1'

    def load_diffusion_model(self):
        path = self.transformer_path
        declared = read_transformer_config(path) if Path(path).is_dir() else {}
        state, metadata = read_component(path, 'diffusion_pytorch_model')
        load_device = comfy.model_management.get_torch_device()
        patcher = load_transformer_patcher(state, metadata, self.dtype, load_device=load_device, declared=declared)
        del state

        merging_adapter = False
        for adapter in parse_merge_adapters(self.model_config.get('merge_adapters')):
            merging_adapter = True
            if is_main_process():
                print(f'Merging adapter {adapter}')
            adapter_path = Path(adapter.path)
            if adapter_path.is_dir():
                adapter_path = adapter_path / 'adapter_model.safetensors'
            patcher = merge_adapter(patcher, adapter_path, adapter.weight)

        # Every ComfyUI layer then casts its weight to the compute dtype per call (differentiably;
        # the weights of a diffusion_model_dtype fp8 model stay fp8 in memory).
        patcher.set_model_compute_dtype(self.compute_dtype)
        with torch.no_grad():
            # Patched where the weights are, on the CPU: merging on the GPU in lowvram mode, as
            # ComfyPipeline does, would leave LowVramPatch weight functions on the layers it
            # did not fit, re-applying the adapter on every call.
            patcher.patch_model()
        self.diffusion_model = patcher.model.diffusion_model
        del patcher

        if diffusion_model_dtype := self.model_config.get('diffusion_model_dtype', None):
            self.dequantize(self.diffusion_model, diffusion_model_dtype)

        self.diffusion_model.train()
        for name, p in self.diffusion_model.named_parameters():
            p.original_name = name
            p.requires_grad_(True)
        if self.patch_quantized_modules(self.diffusion_model) and 'adapter' not in self.config:
            raise ValueError(f'{self.transformer_path} is a quantized checkpoint: you are trying to full finetune '
                             'a quantized model, which will not work. Train an [adapter], or load an unquantized checkpoint.')
        self.learning_rates.check_blocks(len(self.diffusion_model.layers))
        if self.fp16_fold is not None:
            fold_stream(self.diffusion_model, self.fp16_fold)
        self.layer_state = self.new_layer_state(self.diffusion_model)
        if self.stream_spec is not None:
            check_width(self.stream_spec, self.diffusion_model.layers[0].norm1.weight.shape[0])
            self.layer_state.stream = StreamLayout(self.stream_spec, len(self.diffusion_model.layers))
        if self.stream_spec is not None or self.distill is not None:
            # Every rank builds it: the reduction in get_extra_log_scalars is a collective.
            names = self.layer_state.stream.metric_names() if self.stream_spec is not None else ['flow_loss']
            if self.distill is not None:
                names += ['teacher_loss', 'distill_loss', 'distill_lambda']
            self.stream_metrics = StreamMetrics(names)
        if self.layer_encodes_text() and self.on_first_stage():
            # Read now, before DeepSpeed starts, by the ranks whose first layer encodes: in the
            # first step the other stages would wait on the read, and a failed read would leave
            # them waiting instead of failing with it.
            te = self.text_encoders[0]
            te.load_model_if_needed()
            # Straight onto the GPU, freeing its copy in RAM while the transformer is still there
            # too (eight ranks per node each hold both otherwise).
            comfy.model_management.load_models_gpu([te.patcher], force_full_load=True)
        # The starting model of a full fine-tune's [teacher], taken here: to_layers() runs after fp8_training has
        # swapped the student's Linears and attention for fp8 ones, which a later copy would carry along.
        # With several pipeline stages the teacher pipeline builds its layers on every rank (adapter or not: its
        # blocks are a copy, not the student's with the adapter off), one rank at a time and before fp8 training
        # (make_teacher_layers copies then), so the ranks do not all hold a copy from here on.
        if self.distill is not None and self.distill.path is None and (
                not self.teacher_in_pipeline() and 'adapter' not in self.config and self.on_first_stage()):
            self.teacher_snapshot = copy.deepcopy(self.diffusion_model)

    def new_layer_state(self, model):
        return LayerState(model.rope, self.compute_dtype, self.fp16_fold, same_calls=zero_stage(self.config) == 3)

    def resolve_teacher_adapters(self):
        """A teacher with adapters is a copy of its own, read from the transformer again as a `path` teacher is. Without
        a path that is the starting model: the adapters of [model] merge_adapters and then the teacher's."""
        if self.distill is None or not self.distill.merge_adapters or self.distill.path is not None:
            return
        self.distill.path = self.transformer_path
        self.distill.merge_adapters = self.with_own_adapters(self.distill.merge_adapters)

    def with_own_adapters(self, adapters):
        """The adapters that make the starting model with `adapters` out of the transformer."""
        student = parse_merge_adapters(self.model_config.get('merge_adapters'))
        for repeated in repeated_adapters(student, adapters):
            warn_ignored(f'[teacher] merge_adapters: {repeated.path} has the same weights (SHA-256) as an '
                         'adapter of [model] merge_adapters, which the teacher already holds (it is the '
                         'starting model), so it is merged into the teacher twice.')
        return student + list(adapters)

    def teacher_in_pipeline(self):
        """Whether [teacher] runs as a second, forward-only pipeline (model_teacher.TeacherPipeline): with more
        than one pipeline stage. With one, TeacherForward runs it in the first layer."""
        return self.distill is not None and int(self.config.get('pipeline_stages', 1)) > 1

    def fp8_own_teacher(self):
        return self.distill is not None

    def own_teacher_config(self):
        """The [teacher] config train.py builds the teacher pipeline from (its own table, not the generic one)."""
        return self.distill if self.teacher_in_pipeline() else None

    def teacher_label_hooks(self):
        return MossLabelHooks(self.distill is not None and self.distill.references)

    def make_teacher_layers(self, path=None, merge_adapters=()):
        """The layers of the teacher pipeline: a text encoder layer (the captions, when they are not cached), then
        the frozen copy's layers (its own state: no stream vector, never sampling). The copy is the starting model
        (the snapshot load_diffusion_model took) or the transformer at `path`; on the CPU, where the engine moves
        each stage's share to its GPU."""
        adapters = parse_merge_adapters(merge_adapters, '[teacher] merge_adapters')
        if path is None and adapters:
            path, adapters = self.transformer_path, self.with_own_adapters(adapters)
        if path is None:
            # train.py builds the teacher right after load_diffusion_model, before fp8 training and the adapter
            # change the student's modules, so this is the starting model.
            model = self.teacher_snapshot if self.teacher_snapshot is not None else copy.deepcopy(self.diffusion_model)
        else:
            model = self.load_teacher_model(path, adapters)
        self.teacher_snapshot = None
        model.requires_grad_(False).eval()
        state = self.teacher_layer_state = self.new_layer_state(model)
        text_encoder = self.text_encoders[0] if self.layer_encodes_text() else None
        share = self.caption_share()
        layer = TextEncoderLayer(text_encoder, self.dtype, self.text_dim, state, share=share, publishes=share is not None)
        return [layer, *teacher_chain(model, state)]

    def caption_share(self):
        """The captions' embeddings the teacher's text layer leaves for the student's (see TextEncoderLayer); None
        without the teacher pipeline."""
        if not self.teacher_in_pipeline():
            return None
        if getattr(self, '_caption_share', None) is None:
            self._caption_share = {}
        return self._caption_share

    def on_first_stage(self):
        """Whether this rank is on the first pipeline stage (DeepSpeed numbers ranks stage-major)."""
        rank, world = rank_and_world_size()
        return stage_of_rank(rank, world, self.config.get('pipeline_stages', 1),
                             self.config.get('pipeline_placement', DEFAULT_PLACEMENT)) == 0

    def get_call_vae_fn(self, vae):
        def encode(images):
            # fp32 pixels: ComfyUI maps them to -1..1 before casting to the VAE's dtype, so with a
            # float32 VAE nothing is rounded, as in the reference.
            return self.vae_encode(images.to('cuda', torch.float32), vae)

        def fn(images, control_images=None):
            """control_images: a list per sample of its reference images, [3, H, W] each or None for one it lacks (their
            sizes differ, so each is encoded alone). The latents are a list per reference, an entry per sample."""
            result = {'latents': encode(images)}
            if control_images is not None:
                for n in range(len(control_images[0])):
                    result[control_key(n)] = [None if sample[n] is None else encode(sample[n][None])[0]
                                              for sample in control_images]
            return result
        return fn

    def first_stage_extra_bytes(self):
        # TextEncoderLayer holds the ComfyUI encoder in a list, and only the first stage's rank loaded it.
        return text_encoder_bytes(self.text_encoders[0]) if self.layer_encodes_text() else 0

    def text_encoder_file_bytes(self):
        return text_files_bytes(self.text_encoder_path)

    def fp8_text_encoders(self):
        # The wrapper: ComfyUI loads the encoder at the first caption (TextEncoderLayer.encode converts it then).
        return [('text_encoder', self.text_encoders[0])] if self.layer_encodes_text() else []

    def get_text_encoders(self):
        # None to cache nor to run on the captions of a batch: the dataset then hands the batch its captions,
        # which run through the encoder in TextEncoderLayer.
        return [] if self.layer_encodes_text() else self.text_encoders

    def get_call_text_encoder_fn(self, text_encoder):
        @torch.inference_mode()
        def fn(captions, is_video, control_file=None):
            """control_file: for each caption its reference images' path, or a list of them; None without any."""
            # During training the encoder stays on the GPU (see encode_tokens).
            resident = not self.cache_text_embeddings
            if resident:
                load_fully(text_encoder)
            pictures = [()] * len(captions) if control_file is None else [
                [load_vision_picture(path) for path in ([paths] if isinstance(paths, str) else paths or [])]
                for paths in control_file]
            # Trimmed to the real tokens; get_conds pads a batch back.
            result = {'prompt_embeds': [self.encode_prompt(text_encoder, caption, images, resident)
                                        for caption, images in zip(captions, pictures)]}
            if control_file is not None and self.cache_text_embeddings and self.drops_reference_captions:
                # What a dropped caption leaves: the pictures alone, so one per row (utils/dataset.py picks it).
                result['empty_prompt_embeds'] = [self.encode_prompt(text_encoder, '', images) for images in pictures]
            return result
        return fn

    def encode_prompt(self, text_encoder, caption, images=(), resident=False):
        return encode_tokens(text_encoder, self.tokenize(caption, text_encoder.tokenizer, images), self.dtype, self.text_dim,
                             resident=resident)

    def tokenize(self, caption, tokenizer=None, images=()):
        """The caption's tokens as ComfyUI's text encoder takes them, after its pictures, cut at MAX_TEXT_TOKENS
        (on_caption_overflow says what else happens then)."""
        if tokenizer is None:
            if self.tokenizer is None:
                self.tokenizer = MossImageTokenizer()
            tokenizer = self.tokenizer
        tokens = tokenizer.tokenize_with_weights(caption, images=images)
        if tokenizer.last_untruncated_length > MAX_TEXT_TOKENS:
            message = (f'Caption is {tokenizer.last_untruncated_length} tokens with the chat template, '
                       f'truncated to {MAX_TEXT_TOKENS}: {caption[:120]!r}...')
            if self.on_caption_overflow == 'error':
                raise ValueError(message)
            # Once per caption: on the fly, a caption comes back every epoch.
            # On the fly, the first and the last pipeline stage both tokenize each batch.
            digest = hashlib.sha1(caption.encode()).digest()
            if (self.on_caption_overflow == 'warn' and digest not in self.overflow_warned
                    and (not self.layer_encodes_text() or self.on_first_stage())):
                self.overflow_warned.add(digest)
                print(f'WARNING: {message}')
        return tokens

    def get_conds(self, inputs):
        embeds = inputs['prompt_embeds']
        if torch.is_tensor(embeds):
            embeds = list(embeds)
        length = max(e.shape[0] for e in embeds)
        text = embeds[0].new_zeros((len(embeds), length, embeds[0].shape[-1]))
        mask = torch.zeros((len(embeds), length), dtype=torch.bool)
        for i, e in enumerate(embeds):
            if e.shape[0] == 0:
                raise ValueError('An empty text embedding reached MOSS-Image; every prompt has at least the template')
            text[i, :e.shape[0]] = e
            mask[i, :e.shape[0]] = True
        return text, mask

    def load_and_fuse_adapter(self, path):
        raise NotImplementedError('Use merge_adapters in [model] to merge adapters into MOSS-Image')

    def save_model(self, save_dir, sd):
        """diffusers transformer layout: config.json + diffusion_pytorch_model.safetensors.

        The same file is a ComfyUI diffusion model (Load Diffusion Model reads it) and a
        transformer_path for this pipeline, and the folder loads with diffusers, whose model keeps
        the RoPE frequencies as a buffer (rope.bands).
        """
        sd = dict(sd)
        if 'rope.bands' not in sd:
            sd['rope.bands'] = default_rope_bands(sd['layers.0.q_norm.weight'].shape[0])
        unet_config = transformer_unet_config(sd)
        config = {'_class_name': 'MOSSImageTransformer', **unet_config}
        safetensors.torch.save_file(sd, Path(save_dir) / 'diffusion_pytorch_model.safetensors', metadata={'format': 'pt'})
        (Path(save_dir) / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    def model_specific_dataset_config_validation(self, dataset_config):
        for directory in dataset_config.get('directory', []):
            count = sum(re.fullmatch(r'control_path(_\d+)?', key) is not None for key in directory)
            if count > self.max_control_images:
                raise ValueError(f'{directory.get("path")} has {count} reference images per sample (control_path, '
                                 f'control_path_2, ...) and [model] max_reference_images is {self.max_control_images}: '
                                 f'raise it (up to {REFERENCE_IMAGE_LIMIT}), or remove some.')
            sizes = directory.get('size_buckets', dataset_config.get('size_buckets'))
            if sizes is None:
                sizes = directory.get('resolutions', dataset_config.get('resolutions', []))
            for size in sizes if count else []:
                bucket = tuple(size[:2]) if isinstance(size, (list, tuple)) else (size, size)
                full = int(count * bucket[0] * bucket[1] / 256)
                if self.max_reference_tokens and full > self.max_reference_tokens and launcher_rank() == 0:
                    side = round(math.sqrt(self.max_reference_tokens // count)) * 16
                    print(f'{directory.get("path")}: {count} reference images at {bucket[0]} x {bucket[1]} are {full} tokens. '
                          f'max_reference_tokens = {self.max_reference_tokens}: a sample with all of them gets each at the area of '
                          f'{side} x {side}. Raise it, or 0 for no limit, to keep them at the size of the target.')
            if count and not self.has_references:
                raise RuntimeError('MOSS-Image was not told of its reference images: prepare_for_datasets(dataset configs) '
                                   'comes before the datasets are built, as in train.py')

    def get_preprocess_media_file_fn(self):
        preprocess = ImagePreprocess(self.config, support_video=False)
        preprocess.max_reference_tokens = self.max_reference_tokens
        return preprocess

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        mask = inputs['mask']
        if 'prompt_embeds' in inputs:
            text, text_mask = self.get_conds(inputs)
        else:
            # Strings cannot cross pipeline stages: the token ids travel instead, with each
            # caption's length, and TextEncoderLayer encodes them.
            text, text_mask = token_batch([self.tokenize(caption) for caption in inputs['caption']])
        bs, _, h, w = latents.shape
        if mask is not None:
            mask = mask.unsqueeze(1)
            mask = F.interpolate(mask.float(), size=(h, w), mode='nearest-exact')
        sampler = self.noise_sampler if timestep_quantile is not None else self.training_noise_sampler()
        sigma = sampler.sample(bs, timestep_quantile).to(latents.device)
        noise = torch.randn_like(latents)
        s = sigma.view(-1, 1, 1, 1)
        noisy = (1 - s) * latents + s * noise
        target = noise - latents
        # ComfyUI's MOSS-Image takes sigma itself; its timestep embedding scales it by 1000.
        features = (noisy, sigma, text, text_mask)
        keys = [key for key in self.vae_latent_keys[1:] if key in inputs]
        if keys:
            references = pack_references([[inputs[key][i] for key in keys] for i in range(bs)])
            if references is not None:
                tokens, sizes = references
                features = (*features, tokens.float(), sizes)
                if self.distill is None or not self.distill.references:
                    # No noise level in the label: such a batch has the flow loss alone, no [teacher] term (the
                    # released model was not made for references).
                    return features, (target, mask)
        if self.distill is not None:
            # The loss weights the teacher term by the noise level. Like the target it comes from the
            # first stage's draw, so it sits among the tensors the dataloader broadcasts (the mask is last).
            return features, (target, sigma, mask)
        return features, (target, mask)

    def get_loss_fn(self):
        flow_loss = super().get_loss_fn()
        loss_fn = self._loss_fn(flow_loss)

        def scaled_loss_fn(output, label):
            loss = loss_fn(output, label)
            # float16 compute: the gradient of the loss is scaled up (utils/loss_scale.py); the value, which is
            # what is logged and evaluated, is the loss itself (and a loss without a graph stays one).
            if self.loss_scaler is not None:
                loss = self.loss_scaler.scale_loss(loss)
            return loss
        return scaled_loss_fn

    def _loss_fn(self, flow_loss):
        def loss_fn(output, label):
            # (target, mask), or (target, sigma, mask) when [teacher] is on; with the teacher pipeline a training
            # batch's label also carries the teacher velocity after the mask (TeacherPipeline).
            teacher_label = None
            if len(label) == 4:
                *label, teacher_label = label
            target, *rest, mask = label
            sigma = rest[0] if rest else None
            layout = self.layer_state.stream if self.layer_state is not None else None
            stream = teacher = None
            if isinstance(output, (tuple, list)):
                # What FinalLayer carried to the loss in training: the stream vector when stream_loss
                # is on, then the teacher velocity when [teacher] is.
                output, *carried = output
                if layout is not None and carried:
                    stream = carried.pop(0)
                if carried:
                    teacher = carried.pop(0)
            if teacher is None:
                teacher = teacher_label
            if sigma is not None and teacher is None and self.distill is not None and torch.is_grad_enabled():
                raise RuntimeError('[teacher] is on and this is a training batch, but no teacher velocity reached the '
                                   'loss; distillation would silently be off. This is a bug in the layer tuple.')
            loss = flow_loss(output, (target, mask))
            if stream is None and teacher is None:
                if self.distill is not None and sigma is None and torch.is_grad_enabled():
                    # A training batch with reference images, in a run whose other batches have the teacher term.
                    self.stream_metrics.record({'flow_loss': loss})
                return loss
            values = {'flow_loss': loss}
            total = loss
            if stream is not None and layout is not None:
                penalty, terms, parts = layout.penalty(stream, self.training_step)
                values.update({'stream_penalty': penalty, **{f'penalty_{name}': value for name, value in terms.items()},
                               **parts})
                total = total + penalty
            if teacher is not None:
                if self.distill is None or sigma is None:
                    raise RuntimeError('The teacher velocity reached the loss, but [teacher] is off or the label has '
                                       'no noise level')
                term, mean_lambda, distance = distill_loss(output, teacher, sigma, mask, self.training_step,
                                                           self.distill, self.config)
                # A zero-weight link to the teacher tensor: the stage that receives it from an earlier one
                # sends a gradient back for every floating input, and the loss otherwise only reads a
                # detached copy.
                total = total + term + teacher.reshape(-1)[:0].sum().to(term.dtype)
                values.update({'teacher_loss': distance, 'distill_loss': term, 'distill_lambda': mean_lambda})
            if self.stream_metrics is not None:
                self.stream_metrics.record(values)
            return total
        return loss_fn

    def drop_extra_log_scalars(self):
        if self.stream_metrics is not None:
            self.stream_metrics.drop()

    def get_extra_log_scalars(self):
        """The stream penalty numbers of the step (utils/stream_loss.py): train/flow_loss and
        train/stream_penalty (train/loss is their sum), each term unweighted, the write shares and
        target, the stream RMS. train.py calls this on every rank on each step it logs; the
        reduction inside is a collective every rank joins."""
        if self.stream_metrics is None:
            return {}
        return self.stream_metrics.reduce()

    def get_param_groups(self, parameters):
        rates = self.learning_rates
        if not rates.active:
            return super().get_param_groups(parameters)
        # Checked against the whole model: under pipeline parallelism `parameters` is one stage's.
        # A parameter this frozen on an earlier call still counts as trainable.
        trainable = [p.original_name for p in self.diffusion_model.parameters()
                     if p.requires_grad or getattr(p, '_moss_lr_frozen', False)]
        rates.check_used(trainable)
        # Each pipeline stage has its own parameters: the first data-parallel rank of every stage
        # reports them (utils/placement.py says which ranks hold which stage).
        stages = int(self.config.get('pipeline_stages', 1))
        rank, world = rank_and_world_size()
        placement = self.config.get('pipeline_placement', DEFAULT_PLACEMENT)
        report = data_rank_of_rank(rank, world, stages, placement) == 0
        where = f' (pipeline stage {stage_of_rank(rank, world, stages, placement)})' if stages > 1 else ''
        groups = rates.groups(parameters, report=report, where=where)
        if not groups:
            raise ValueError(f'The learning rate settings freeze every parameter of this pipeline stage{where}: '
                             'block_lr_scale or a <part>_lr of 0 covers all it holds. Use fewer pipeline_stages, '
                             'or let some of its blocks train.')
        # The cosine schedules end at an absolute eta_min (utils/lr_schedule.py), unless lr_scheduler_min_ratio
        # sets a floor relative to each group's own rate.
        low = sorted({g['lr'] for g in groups if g['lr'] < COSINE_ETA_MIN})
        absolute_floor = self.config.get('lr_scheduler_min_ratio') is None
        if low and absolute_floor and str(self.config.get('lr_scheduler', '')).startswith('cosine') and report:
            logging.warning(f'Learning rates{where} {", ".join(f"{lr:g}" for lr in low)} are below the cosine '
                            f'schedule\'s floor of {COSINE_ETA_MIN:g}: those groups rise towards it rather than decay.')
        for p in parameters:
            if not p.requires_grad:
                p._moss_lr_frozen = True
        return groups

    def to_layers(self):
        model = self.diffusion_model
        state = self.layer_state
        # The text encoder layer is there either way (see TextEncoderLayer), a pass-through when
        # embeddings are cached.
        text_encoder = self.text_encoders[0] if self.layer_encodes_text() else None
        layers = [TextEncoderLayer(text_encoder, self.dtype, self.text_dim, state, self.build_teacher(),
                                   share=self.caption_share()),
                  InitialLayer(model, state)]
        for i, block in enumerate(model.layers):
            layers.append(TransformerLayer(block, i, self.offloader, state, len(model.layers)))
        layers.append(FinalLayer(model, state))
        return layers

    def build_teacher(self):
        """The frozen starting model for [teacher] (TeacherForward), on the ranks that run the first
        pipeline stage; None when [teacher] is off or on the other stages.

        An adapter: the model's own blocks with the adapter switched off, nothing to copy (with
        several pipeline stages the teacher is a pipeline of its own, make_teacher_layers). A full fine-tune: a copy
        of the model as loaded, frozen, on the GPU of every rank of stage 0; the rest of the stages never run it.
        """
        if self.distill is None or not self.on_first_stage() or self.teacher_in_pipeline():
            return None
        model = self.diffusion_model
        # Its own state: no stream vector and never sampling, so the layers it builds are the plain forward.
        state = self.new_layer_state(model)
        path = self.distill.path
        if path is None and 'adapter' in self.config:
            return TeacherForward(model, state, lambda: adapter_switched_off(self.lora_model), self.distill_finished,
                                  self.distill.references)
        if path is None and self.teacher_snapshot is None:
            raise RuntimeError('[teacher]: the starting model was not copied by load_diffusion_model (a full fine-tune '
                               'copies it there, before fp8 training changes the student)')
        copy_of_model = (self.teacher_snapshot if path is None else self.load_teacher_model(path, self.distill.merge_adapters))
        copy_of_model.requires_grad_(False).eval()
        copy_of_model.to(comfy.model_management.get_torch_device())
        state.rope_fn = copy_of_model.rope
        if is_main_process():
            size = sum(p.numel() * p.element_size() for p in copy_of_model.parameters()) / 2**30
            print(f'MOSS-Image: [teacher] keeps a frozen copy of {"the starting model" if path is None else path} '
                  f'({size:.1f} GiB) on the GPU of every rank of the first pipeline stage')
        fp8_training.prepare_teacher([copy_of_model], self)
        return TeacherForward(copy_of_model, state, finished=self.distill_finished, references=self.distill.references)

    def distill_finished(self):
        """Whether [teacher]'s decay has reached 0 for good (the loss reads no teacher velocity from here on)."""
        d = self.distill
        return d is not None and d.decay != 'none' and self.training_step >= d.decay_steps

    def load_teacher_model(self, path, adapters=()):
        """The transformer at `path` with `adapters` merged in, loaded the way the starting one is (dtype, fp16 fold) on a copy
        of the pipeline, so the student's diffusion_model and layer state stay as they are."""
        teacher = object.__new__(type(self))
        teacher.__dict__.update(self.__dict__)
        teacher.transformer_path = path
        # the adapters merged into the student's base are not part of this checkpoint; the teacher's own are
        teacher.model_config = {k: v for k, v in self.model_config.items() if k != 'merge_adapters'}
        if adapters:
            teacher.model_config['merge_adapters'] = list(adapters)
        teacher.load_diffusion_model()
        return teacher.diffusion_model

    def enable_block_swap(self, blocks_to_swap):
        model = self.diffusion_model
        blocks = model.layers
        num_blocks = len(blocks)
        assert blocks_to_swap <= num_blocks - 2, (
            f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.')
        self.offloader = ModelOffloader(
            'Block', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'),
            self.config['reentrant_activation_checkpointing'])
        model.layers = None
        model.to('cuda')
        model.layers = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()

    def sample_setting(self, key):
        value = self.model_config.get(key, SAMPLE_DEFAULTS[key])
        return list(value) if isinstance(value, (list, tuple)) else value

    @torch.no_grad()
    def prepare_sample_test(self, prompt, negative_prompt=None, cfg=None, device='cuda'):
        """Encode the preview prompts. The guidance comes from the sample_* keys (the reference
        pipeline's settings by default), not from `cfg`: train.py passes cfg=1 for every model."""
        if negative_prompt is None:
            negative_prompt = self.sample_setting('sample_negative_prompt')
        self.sample_cfg = float(self.sample_setting('sample_cfg'))
        # Both prompts see the pictures, as the node is used for both.
        pictures = [load_vision_picture(path) for path in self.sample_references()]
        if pictures and not self.has_references:
            # The training data has no pictures, so the encoder it was given has no vision tower.
            self.text_encoders = [ModelWrapper(lambda: load_text_encoder(self.text_encoder_path, vision=True))]
        te = self.text_encoders[0]
        te.load_model_if_needed()
        embeds = [self.encode_prompt(te, prompt, pictures)]
        self.conds = tuple(t.to(device) for t in self.get_conds({'prompt_embeds': embeds}))
        if self.sample_cfg != 1:
            embeds = [self.encode_prompt(te, negative_prompt, pictures)]
            self.unconds = tuple(t.to(device) for t in self.get_conds({'prompt_embeds': embeds}))
        comfy.model_management.unload_all_models()

    def _skip_set(self, key):
        layers = self.sample_setting(key) or []
        num_layers = len(self.diffusion_model.layers)
        for layer in layers:
            if type(layer) is not int or not 0 <= layer < num_layers:
                raise ValueError(f'{key} entries must be block indices in [0, {num_layers}), got {layer!r}')
        return frozenset(layers)

    def _predict(self, x, t, conds, skip=frozenset()):
        self.layer_state.skip_layers = skip
        self.layer_state.sampling = True
        try:
            return self.pipeline_model((x, t, *conds, *self.sample_reference_tokens)).float()
        finally:
            self.layer_state.skip_layers = frozenset()
            self.layer_state.sampling = False

    @torch.no_grad()
    def encode_sample_references(self, w, h, device):
        """The sample_reference_images as the model takes them (pack_references), sized as in training: scaled to the
        area of the image to make (max_reference_tokens), whose size they do not change. () without any."""
        paths = self.sample_references()
        if not paths:
            return ()
        preprocess = self.get_preprocess_media_file_fn()
        self.vae.load_model_if_needed()
        latents = [self.vae_encode(pixels[None].to(device), None)[0] for pixels in preprocess.preprocess_controls(paths, (w, h, 1))]
        return tuple(t.to(device) for t in pack_references([latents]))

    @torch.no_grad()
    def sample(self, w=1024, h=1024, steps=None, seed=None, noise=None, decode=True):
        """One image, w x h whatever the sample_reference_images are, with the released pipeline's sampler: Euler over
        MOSSImageScheduler's snapped sigmas, CFG in fp32 whose negative branch skips sample_uncond_skip_layers, and
        optional skip-layer guidance, active for sample_slg_start <= step/steps < sample_slg_stop."""
        steps = int(steps or self.sample_setting('sample_steps'))
        seed = self.sample_setting('sample_seed') if seed is None else seed
        cfg = self.sample_cfg
        uncond_skip = self._skip_set('sample_uncond_skip_layers')
        slg_layers = self._skip_set('sample_slg_layers')
        slg_scale, slg_start, slg_stop = self._guidance_settings()
        h, w = h // 16 * 16, w // 16 * 16
        device = self.conds[0].device
        if noise is None:
            generator = torch.Generator(device=device).manual_seed(seed)
            noise = torch.randn((1, LATENT_CHANNELS, h // 16, w // 16), device=device, dtype=torch.float32,
                                generator=generator)
        x = noise.to(device=device, dtype=torch.float32)
        sigmas = inference_sigmas(steps, float(self.sample_setting('sample_shift'))).to(device)
        num_steps = len(sigmas)
        self.sample_reference_tokens = self.encode_sample_references(w, h, device)
        # The references' keys and values are the same at every step and for every prompt.
        self.layer_state.reference_cache = {} if self.sample_reference_tokens else None
        try:
            x = self._sample_steps(x, sigmas, cfg, uncond_skip, slg_layers, slg_scale, slg_start, slg_stop)
        finally:
            self.sample_reference_tokens = ()
            self.layer_state.reference_cache = None
        if not decode:
            return x
        self.vae.load_model_if_needed()
        img = self.vae_decode(x)
        comfy.model_management.unload_all_models()
        return img

    def preview_settings(self, edits):
        return {**super().preview_settings(edits), 'seed': int(self.sample_setting('sample_seed')),
                'steps': int(self.sample_setting('sample_steps')), 'cfg': float(self.sample_setting('sample_cfg')),
                'shift': float(self.sample_setting('sample_shift')),
                'negative_prompt': self.sample_setting('sample_negative_prompt')}

    def preview_text_encoders(self, references):
        # Its prompts are encoded at start-up also when the first layer encodes the captions of the batches.
        if references and not self.has_references:
            # The training data has no pictures, so the encoder it was given has no vision tower.
            return [ModelWrapper(lambda: load_text_encoder(self.text_encoder_path, vision=True))]
        return self.text_encoders

    @contextmanager
    def preview_noise_levels(self):
        sampler, self.noise_sampler = self.noise_sampler, GivenNoiseLevel()
        try:
            yield
        finally:
            self.noise_sampler = sampler
            self.layer_state.reference_cache = None

    def preview_sigmas(self, sample):
        return inference_sigmas(sample['steps'], sample['shift']).tolist()

    def _guidance_settings(self):
        start, stop = float(self.sample_setting('sample_slg_start')), float(self.sample_setting('sample_slg_stop'))
        scale = float(self.sample_setting('sample_slg_scale'))
        if not 0 <= start <= stop <= 1:
            raise ValueError('Need 0 <= sample_slg_start <= sample_slg_stop <= 1')
        if not math.isfinite(scale) or scale < 0:
            raise ValueError('sample_slg_scale must be finite and nonnegative')
        return scale, start, stop

    def preview_check(self, sample):
        self._guidance_settings()

    def preview_probe(self, sample):
        for key in ('sample_uncond_skip_layers', 'sample_slg_layers'):
            self._skip_set(key)
        super().preview_probe(sample)

    def preview_guidance(self, predict, step, steps, sample):
        """_sample_steps' guidance; preview_branch skips the layers the names stand for."""
        scale, start, stop = self._guidance_settings()
        active = start <= step / steps < stop
        conditional = prediction = predict('cond')
        if sample['cfg'] != 1:
            uncond = predict('uncond_skip' if active else 'uncond', 'uncond')
            prediction = uncond + sample['cfg'] * (conditional - uncond)
        if active and scale > 0 and self.sample_setting('sample_slg_layers'):
            skipped = predict('skip')
            if sample['cfg'] == 1:
                prediction = skipped
            prediction = prediction + scale * (conditional - skipped)
        return prediction

    @contextmanager
    def preview_branch(self, branch, step):
        state = self.layer_state
        key = {'uncond_skip': 'sample_uncond_skip_layers', 'skip': 'sample_slg_layers'}.get(branch)
        if step == 0 and branch == 'cond':
            # The references' keys and values are the same at every step of a sample and for both prompts.
            state.reference_cache = {}
        state.skip_layers, state.sampling = self._skip_set(key) if key else frozenset(), True
        try:
            yield
        finally:
            state.skip_layers, state.sampling = frozenset(), False

    def rl_check(self, sample):
        if sample['cfg'] != 1:
            self._guidance_settings()
            for key in ('sample_uncond_skip_layers', 'sample_slg_layers'):
                self._skip_set(key)

    @contextmanager
    def rl_branch(self, branch, step, fresh):
        if fresh:
            self.layer_state.reference_cache = {}
        with self.preview_branch(branch, step):
            yield

    @contextmanager
    def turbo_teacher_branch(self, branch, step, fresh):
        own, self.layer_state = self.layer_state, self.teacher_layer_state
        try:
            with self.rl_branch(branch, step, fresh):
                yield
        finally:
            self.layer_state = own

    def _sample_steps(self, x, sigmas, cfg, uncond_skip, slg_layers, slg_scale, slg_start, slg_stop):
        num_steps = len(sigmas)
        for i in tqdm(range(num_steps), desc='Sampling'):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1] if i + 1 < num_steps else torch.zeros_like(sigma)
            t = sigma.view(1).float()
            active = slg_start <= i / num_steps < slg_stop
            conditional = self._predict(x, t, self.conds)
            prediction = conditional
            if cfg != 1:
                uncond = self._predict(x, t, self.unconds, uncond_skip if active else frozenset())
                prediction = uncond + cfg * (conditional - uncond)
            if slg_layers and slg_scale > 0 and active:
                skipped = self._predict(x, t, self.conds, slg_layers)
                if cfg == 1:
                    prediction = skipped
                prediction = prediction + slg_scale * (conditional - skipped)
            x = x + (sigma_next - sigma) * prediction
        return x


def encode_tokens(text_encoder, tokens, dtype, text_dim=TEXT_DIM, resident=False):
    """One prompt's embedding: [tokens, text_dim] in dtype.

    One prompt per forward and no padding, as the reference does: Qwen3.5's gated-delta layers
    would see the pad tokens of a padded batch. resident: the encoder is already fully on its
    device, so ComfyUI's loader is skipped. Its memory manager runs on every call otherwise, which
    empties the CUDA cache and synchronizes the device, and may offload part of the encoder; the
    computation is encode_from_tokens's either way.
    """
    if resident:
        model = text_encoder.cond_stage_model
        model.reset_clip_options()
        if text_encoder.layer_idx is not None:
            model.set_clip_options({'layer': text_encoder.layer_idx})
        device = text_encoder.patcher.load_device
        model.set_clip_options({'execution_device': device})
        with comfy.model_management.cuda_device_context(device):
            out = model.encode_token_weights(tokens)
        out = {'cond': out[0], **(out[2] if len(out) > 2 else {})}
    else:
        out = text_encoder.encode_from_tokens(tokens, return_dict=True)
    cond = out['cond']
    mask = out.get('attention_mask')
    if mask is not None and not bool(mask.bool().all()):
        raise RuntimeError('The text encoder padded a single prompt; expected an all-ones mask')
    if cond.shape[0] != 1 or cond.shape[-1] != text_dim:
        raise RuntimeError(f'Expected one [1, L, {text_dim}] text embedding, got {tuple(cond.shape)}')
    return cond[0].to(dtype)


def load_fully(text_encoder):
    """Onto the GPU as a whole, once: a partial (low VRAM) load would stream weights in every step."""
    if not fully_loaded(text_encoder.patcher):
        comfy.model_management.load_models_gpu([text_encoder.patcher], force_full_load=True)


def fully_loaded(patcher):
    """Whether ComfyUI holds the model entirely on its load device (no low-VRAM offload)."""
    return (patcher in comfy.model_management.loaded_models() and not patcher.model.model_lowvram
            and patcher.loaded_size() >= patcher.model_size()
            and patcher.current_loaded_device() == patcher.load_device)


def token_batch(token_lists):
    """(ids, lengths): the prompts' token ids right-padded into one long tensor, and their counts."""
    rows = []
    for tokens in token_lists:
        (row,) = tokens['qwen35_9b']
        ids = []
        for token, weight in row:
            if not isinstance(token, int) or weight != 1.0:
                raise ValueError('MOSS-Image takes plain token ids (no embeddings or weights) on the fly')
            ids.append(token)
        rows.append(ids)
    ids = torch.zeros((len(rows), max(len(r) for r in rows)), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    return ids, torch.tensor([len(r) for r in rows], dtype=torch.long)


# Eval embeddings kept between eval passes (train.py evaluates the same captions once per timestep
# quantile), on the CPU, up to this many bytes.
EVAL_CACHE_BYTES = 2 << 30
SHARED_CAPTIONS = 1024


class TextEncoderLayer(nn.Module):
    """Captions encoded during training (cache_text_embeddings = false): token ids and lengths
    in, the same right-padded embeddings and mask as cached ones (get_conds) out. Embeddings
    (cached ones, or the --test_sample preview's) pass through.

    The first layer whether embeddings are cached or not: DeepSpeed saves and loads each layer by
    its index, so the layout must not depend on the setting, or a resume after changing it would
    load every block's weights into the next block.

    The encoder is ComfyUI's, frozen, held in a list so it is not this layer's submodule: it
    stays out of DeepSpeed's checkpoints and parameter counts, and ComfyUI moves it to the GPU.
    Not checkpointable: recomputing a 9B forward to save its output would be a bad trade.

    It also runs the teacher of [teacher] (TeacherForward): the frozen starting model's velocity for the
    batch, which rides the pipeline after the embeddings to the loss. Here, and not in InitialLayer,
    because this layer is never activation-checkpointed: the teacher forward runs once per
    micro-batch instead of again in backward. Training batches only; eval and sampling leave it out.
    """

    def __init__(self, text_encoder, dtype, text_dim=TEXT_DIM, state=None, teacher=None, share=None,
                 publishes=False):
        super().__init__()
        self.text_encoder = [] if text_encoder is None else [text_encoder]
        # Held in a list, like the encoder: its weights are not this layer's parameters, so they stay out
        # of DeepSpeed's checkpoints, parameter counts and the optimizer.
        self.teacher = [] if teacher is None else [teacher]
        self.state = state
        self.dtype = dtype
        self.text_dim = text_dim
        self.eval_cache = {}
        self.eval_cache_bytes = 0
        # With the teacher pipeline the teacher's text layer (publishes) and the student's read one dict, so a caption
        # is encoded once per step: the teacher runs first and leaves its embedding, the student takes it.
        self.share = share
        self.publishes = publishes

    def encode(self, ids, lengths, device):
        if not self.text_encoder:
            raise RuntimeError('Got token ids but MOSS-Image caches its text embeddings (no text encoder is loaded)')
        (te,) = self.text_encoder
        te.load_model_if_needed()
        fp8_training.prepare_text_encoder(te, 'text_encoder', self.dtype)
        load_fully(te)
        training = torch.is_grad_enabled()
        if training and self.eval_cache:
            self.eval_cache.clear()
            self.eval_cache_bytes = 0
        # The teacher layer runs without grad on training captions: its caption embeddings are not an eval cache.
        use_eval_cache = not training and not self.publishes
        embeds = []
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            for row, n in zip(ids.tolist(), lengths):
                key = tuple(row[:n])
                embed = self.eval_cache.get(key) if use_eval_cache else None
                if embed is None and self.share is not None:
                    embed = self.share.pop(key, None) if training else self.share.get(key)
                if embed is None:
                    tokens = {'qwen35_9b': [[(token, 1.0) for token in key]]}
                    embed = encode_tokens(te, tokens, self.dtype, self.text_dim, resident=True)
                    size = embed.numel() * embed.element_size()
                    if use_eval_cache and self.eval_cache_bytes + size <= EVAL_CACHE_BYTES:
                        self.eval_cache[key] = embed.cpu()
                        self.eval_cache_bytes += size
                if self.publishes:
                    if len(self.share) >= SHARED_CAPTIONS:
                        self.share.clear()
                    self.share[key] = embed
                embeds.append(embed.to(device))
        return embeds

    @torch.compiler.disable
    def forward(self, inputs):
        x, sigma, ids, lengths, *references = inputs
        if torch.is_floating_point(ids):
            text, mask = ids, lengths
        else:
            lengths = lengths.tolist()
            embeds = self.encode(ids, lengths, x.device)
            text = embeds[0].new_zeros((len(embeds), max(lengths), self.text_dim))
            mask = torch.zeros((len(embeds), max(lengths)), dtype=torch.bool, device=x.device)
            for i, e in enumerate(embeds):
                text[i, :e.shape[0]] = e
                mask[i, :e.shape[0]] = True
        outputs = make_contiguous(x, sigma, text, mask)
        # A batch with reference images only with [teacher] references: the released model knows nothing of them, so it
        # has nothing to say about their targets (prepare_inputs leaves the noise level out of such a label as well).
        if (self.teacher and (self.teacher[0].references or not references) and self.training
                and torch.is_grad_enabled() and not self.state.sampling):
            outputs = make_contiguous(*outputs, self.teacher[0].velocity(x, sigma, text, mask, *references))
        if references:
            outputs = make_contiguous(*outputs, *references)
        # Marked here, in a layer that is never checkpointed, as Iris does: a stage that ends with
        # this layer sends them to the next one and runs backward on them, and reentrant
        # checkpointing decides from its inputs whether the next layer's parameters get gradients.
        # Not under no_grad: sampling passes its own tensors (the prompt's embeddings) through.
        if torch.is_grad_enabled():
            for tensor in outputs:
                if torch.is_floating_point(tensor) and not tensor.requires_grad:
                    tensor.requires_grad_(True)
        return outputs


@contextmanager
def adapter_switched_off(lora_model):
    """PEFT's disable_adapter() with the trainable flags put back afterwards.

    Switching adapters off clears requires_grad on the adapter weights and switching them on sets it
    on every one of them again, which would also thaw a weight train.py froze (a zero learning rate)
    and leave it without a slot in the optimizer. The flags are restored on the way out.
    """
    flags = [(p, p.requires_grad) for p in lora_model.parameters()]
    try:
        with lora_model.disable_adapter():
            yield
    finally:
        for p, flag in flags:
            if p.requires_grad != flag:
                p.requires_grad_(flag)


class MossLabelHooks(LabelHooks):
    """The labels of the teacher pipeline. (target, sigma, mask) takes the teacher's velocity after the mask, in float32
    as TeacherForward's. (target, mask) is a batch with reference images without [teacher] references, which has no
    teacher term: every rank still runs the teacher together (the stages in between cannot tell the batches apart),
    without the references, and its output is dropped. references: the teacher is given them."""

    def __init__(self, references=False):
        super().__init__(label_targets=1, keep_float32=True)
        self.references = references

    def inputs(self, features, label):
        return tuple(features if self.references else features[:4])

    def with_teacher(self, label, teacher_outputs):
        return tuple(label) if len(label) == 2 else super().with_teacher(label, teacher_outputs)

    def without_teacher(self, label):
        return tuple(label) if len(label) == 2 else super().without_teacher(label)


def teacher_chain(model, state, offloader=None):
    """InitialLayer, the blocks and FinalLayer of `model` (a frozen copy) with a state of their own."""
    if offloader is None:
        offloader = ModelOffloader('dummy', [], 0, 0, True,
                                   torch.device('cuda' if torch.cuda.is_available() else 'cpu'), False, debug=False)
    count = len(model.layers)
    return [InitialLayer(model, state),
            *[TransformerLayer(block, i, offloader, state, count) for i, block in enumerate(model.layers)],
            FinalLayer(model, state)]


class TeacherForward:
    """The velocity of the model the run started from, for [teacher]: the same layers as the student
    (InitialLayer, the blocks, FinalLayer), run under no_grad on the student's noisy latent, noise
    level and text, with a state of their own (no stream vector, never sampling).

    `adapter_off` is a context manager factory that switches the student's adapter off (PEFT's
    disable_adapter) when the student shares the blocks; it is None for a full fine-tune, whose
    teacher is a separate frozen copy. Not an nn.Module: nothing in it is the student's. `references`: whether it
    also runs for the batches with reference images ([teacher] references).
    """

    def __init__(self, model, state, adapter_off=None, finished=None, references=False):
        self.references = references
        self.adapter_off = adapter_off
        self.finished = finished
        self.state = state
        offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                                   False, debug=False)
        self.layers = teacher_chain(model, state, offloader)

    @torch.no_grad()
    def velocity(self, x, sigma, text, mask, *references):
        """The prediction for the batch, in float32. The inputs are detached first: InitialLayer marks
        its floating inputs as requiring grad, which must not reach the student's tensors.

        Once the decay has reached 0 the loss ignores the velocity: it is zeros of the prediction's shape, and a
        teacher copy of its own (a full fine-tune's) is freed."""
        if self.finished is not None and self.finished():
            self.release()
            return torch.zeros(x.shape, dtype=torch.float32, device=x.device)

        inputs = tuple(t.detach() for t in (x, sigma, text, mask, *references))
        # The adapter case runs the student's own blocks, with their fp8 layers and calibration: the teacher's attention
        # is bf16, and its Linear layers fp8 only with [fp8_training] teacher = true
        with fp8_training.teacher_run(), (self.adapter_off() if self.adapter_off is not None else nullcontext()):
            for layer in self.layers:
                inputs = layer(inputs)
        return inputs.detach().float()

    def release(self):
        """Free the copy's weights. With the adapter case the layers are the student's own blocks: kept."""
        if self.adapter_off is None and self.layers:
            from utils.model_teacher import empty_weights, free_gpu_cache
            empty_weights(self.layers)
            self.layers = []
            free_gpu_cache()


class _Group:
    """Samples of a batch that share a call of each block: their indices, text lengths and reference sizes."""

    def __init__(self, indices, lengths, shapes):
        self.indices, self.lengths, self.shapes = indices, lengths, shapes

    @property
    def uniform(self):
        """Whether the samples are of one length and have references of the same sizes: no padding, no mask."""
        return all(key == (self.lengths[0], self.shapes[0]) for key in zip(self.lengths, self.shapes))

    @property
    def length(self):
        return max(self.lengths)

    @property
    def with_references(self):
        return tuple(i for i, shapes in zip(self.indices, self.shapes) if shapes)

    @property
    def reference_length(self):
        return max(map(_tokens, self.shapes))


class _Tables:
    """What a group's block calls take besides the tokens. Masks and valid rows are None where nothing is padded."""

    def __init__(self, pe, reference_pe=None):
        # [1 or B, tokens, ...]: the image and text tokens; the references of the samples that have any.
        self.pe, self.reference_pe = pe, reference_pe
        # Additive key masks [B, 1, 1, keys]: the text refiner's, the references', and the blocks' (image, text, references).
        self.text_mask = self.reference_mask = self.mask = None
        # [B, tokens], True for real tokens: the image and text; the references.
        self.valid = self.reference_valid = None


def _without_padding(rows, valid):
    """Padding rows are zero between the layers: the stream penalties and float16's range count on it."""
    return rows if valid is None else rows.masked_fill(~valid[..., None], 0)


def _regrouped(kvs, groups):
    """The keys and values of _run_references for other groups of the same samples: prompts of several lengths and their empty
    prompts, all of one length, are not grouped alike."""
    wanted = {group.with_references: group for group in groups if group.with_references}
    if all(indices in kvs for indices in wanted):
        return kvs
    rows = {index: kv[place:place + 1] for indices, kv in kvs.items() for place, index in enumerate(indices)}

    def fitted(kv, length):
        # The padding of one group is not that of another; what is cut off or added are padding keys.
        return kv[:, :, :length] if kv.shape[2] >= length else F.pad(kv, (0, 0, 0, length - kv.shape[2]))

    return {indices: kvs[indices] if indices in kvs else torch.cat([fitted(rows[i], group.reference_length) for i in indices])
            for indices, group in wanted.items()}


def _groups(lengths, reference_sizes=None, image_tokens=0, separate=False, packed=False, calls=None):
    """The batch as _Group's, each run in one call of a block.

    Without packed: samples of the same text length and reference sizes together, in first-seen order, as ComfyUI runs one
    sample: no padding token and no attention mask reaches a block. separate: a group per sample.
    packed: samples of several lengths too, padded and with a key mask (utils/attention.py packs the keys), as long as the
    padding stays within MAX_PADDING. calls: this many groups, whatever their padding (LayerState.agreed_calls).
    """
    shapes = [()] * len(lengths) if reference_sizes is None else [
        tuple((h, w) for h, w in sample if h * w) for sample in reference_sizes]
    if calls is not None:
        return _joined_groups(lengths, shapes, image_tokens, calls)
    if separate and not packed:
        return [_Group([i], [n], [shape]) for i, (n, shape) in enumerate(zip(lengths, shapes))]
    alike = OrderedDict()
    for i, key in enumerate(zip(lengths, shapes)):
        alike.setdefault(key, []).append(i)
    if not packed:
        return [_Group(indices, [n] * len(indices), [shape] * len(indices)) for (n, shape), indices in alike.items()]
    # Neighbours in size are the ones to join.
    order = sorted(alike, key=lambda key: (_tokens(key[1]), key[0]))
    joined = []
    for key in order:
        if joined and _padding_share([*joined[-1], key], alike, image_tokens) <= MAX_PADDING:
            joined[-1].append(key)
        else:
            joined.append([key])
    groups = []
    for keys in joined:
        rows = sorted((i, *key) for key in keys for i in alike[key])
        groups.append(_Group([i for i, _, _ in rows], [n for _, n, _ in rows], [shape for _, _, shape in rows]))
    return sorted(groups, key=lambda group: group.indices[0])


def _joined_groups(lengths, shapes, image_tokens, calls):
    """`calls` groups: neighbours in size joined where that adds the least padding. Each has a sample with references when
    the batch has any."""
    samples = sorted(range(len(lengths)), key=lambda i: (_tokens(shapes[i]), lengths[i]))
    groups = [[i] for i in samples]
    without = sum(not shapes[i] for i in samples)
    if 0 < without < len(samples):
        groups = [samples[:without + 1], *groups[without + 1:]]

    def rows(group):
        referring = [_tokens(shapes[i]) for i in group if shapes[i]]
        return len(group) * (image_tokens + max(lengths[i] for i in group)) + len(referring) * max(referring, default=0)

    while len(groups) > calls:
        added = [rows(a + b) - rows(a) - rows(b) for a, b in zip(groups, groups[1:])]
        place = added.index(min(added))
        groups[place:place + 2] = [groups[place] + groups[place + 1]]
    groups = sorted(sorted(group) for group in groups)
    return [_Group(group, [lengths[i] for i in group], [shapes[i] for i in group]) for group in groups]


def _padding_share(keys, alike, image_tokens):
    """Padding tokens to real tokens of a group of `keys` (text length, reference sizes)."""
    counts = [len(alike[key]) for key in keys]
    text, references = [n for n, _ in keys], [_tokens(shapes) for _, shapes in keys]
    real = sum(c * (image_tokens + n + r) for c, n, r in zip(counts, text, references))
    full = sum(counts) * (image_tokens + max(text)) + max(references) * sum(c for c, r in zip(counts, references) if r)
    return full / real - 1


def _tokens(shapes):
    return sum(h * w for h, w in shapes)


def _split_references(tensors, count):
    """(the other tensors, the last `count` ones) of what follows the fixed start of a layer's tuple when the batch has
    reference images, else (tensors, None). Their sizes [B, N, 2] close the tuple, the only int64 tensor of three
    dimensions there is."""
    if tensors and tensors[-1].ndim == 3 and tensors[-1].dtype == torch.int64:
        return list(tensors[:-count]), tuple(tensors[-count:])
    return list(tensors), None


def _select(rows, indices, length):
    """The first `length` tokens of the samples `indices`."""
    return rows[:, :length] if len(indices) == rows.shape[0] else rows[indices, :length]


def pack_references(samples):
    """(tokens [B, R, C], sizes [B, N, 2]) of each sample's reference latents ([C, h, w] each, None: absent), one after
    the other, zero-padded to the longest sample; None when no sample has any. An absent picture leaves no gap: the
    ones that are there are numbered 1, 2, 3 ... in the prompt and in the positions alike."""
    samples = [[latent for latent in sample if latent is not None] for sample in samples]
    if not any(samples):
        return None
    first = next(latent for sample in samples for latent in sample)
    sizes = torch.zeros((len(samples), max(len(s) for s in samples), 2), dtype=torch.int64, device=first.device)
    rows = []
    for i, sample in enumerate(samples):
        for n, latent in enumerate(sample):
            sizes[i, n] = torch.tensor(latent.shape[-2:])
        rows.append(torch.cat([latent.flatten(1).T for latent in sample]) if sample else first.new_zeros(0, first.shape[0]))
    tokens = first.new_zeros(len(rows), max(r.shape[0] for r in rows), first.shape[0])
    for i, row in enumerate(rows):
        tokens[i, :row.shape[0]] = row
    return tokens, sizes


def _assemble(pieces, batch, total):
    """Samples back into one right-padded (batch, total, dim) tensor, in batch order."""
    rows = [None] * batch
    for indices, values in pieces:
        for j, i in enumerate(indices):
            rows[i] = values[j:j + 1]
    return torch.cat([F.pad(row, (0, 0, 0, total - row.shape[1])) for row in rows])


def _tie(out, *unused):
    """`out` with a zero-weight dependency on tensors this layer does not otherwise consume.

    Under pipeline parallelism every floating tensor a stage receives is given requires_grad, and
    DeepSpeed asserts each one gets a gradient to send back; the zero term gives it one.
    """
    for t in unused:
        if torch.is_floating_point(t) and t.requires_grad:
            out = out + t.reshape(-1)[:0].sum().to(out.dtype)
    return out


class InitialLayer(nn.Module):
    """MOSSImage._forward up to the blocks: the time embedding and both modulations, the image
    tokens, and the text refined at each sample's own length."""

    def __init__(self, model, state):
        super().__init__()
        self.video_embedder = model.video_embedder
        self.text_embedder = model.text_embedder
        self.time_embedding = model.time_embedding
        self.shared_block_modulation = model.shared_block_modulation
        self.video_head_modulation = model.video_head_modulation
        self.latent_channels = model.latent_channels
        self.state = state

    # Inputs whose first dim is not the batch, for the replay of utils/nan_check.py.
    batch_shared_inputs = ()

    @torch.compiler.disable
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        x, sigma, text, text_mask, *teacher = inputs
        # The references' packed latent tokens and their sizes (prepare_inputs).
        teacher, references = _split_references(teacher, 2)
        batch, channels, height, width = x.shape
        if channels != self.latent_channels:
            raise ValueError(f'Expected {self.latent_channels} latent channels, got {channels}')
        device = x.device
        dtype = self.state.compute_dtype
        text_mask = text_mask.bool()
        lengths = text_mask.sum(1)
        expected = torch.arange(text_mask.shape[1], device=device)[None] < lengths[:, None]
        if not torch.equal(text_mask, expected):
            raise ValueError('The text mask must mark a prefix of each row (right padding)')
        lengths_list = lengths.tolist()
        if min(lengths_list) == 0:
            raise ValueError('Each sample needs at least one valid text token.')

        # ComfyUI hands the model its inputs in the compute dtype (BaseModel._apply_model).
        sigma = sigma.to(device=device, dtype=torch.float32).reshape(-1).expand(batch)
        vec = self.time_embedding(timestep_embedding(sigma, FREQ_DIM).to(dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1))
        head = self.video_head_modulation(vec).unflatten(-1, (2, -1))

        hw = height * width
        video = self.video_embedder(x.to(dtype).flatten(2).transpose(1, 2))
        text = text.to(dtype)
        fold = self.state.fold
        if fold is not None:
            video = video * fold
        ref_out = []
        if references is not None:
            ref_tokens, ref_sizes = references
            real = torch.arange(ref_tokens.shape[1], device=device)[None] < ref_sizes.prod(-1).sum(1, keepdim=True)
            refs = _without_padding(self.video_embedder(ref_tokens.to(dtype)), real)
            if fold is not None:
                refs = refs * fold
            # References are clean images: t = 0, one modulation for the whole batch.
            ref_vec = self.time_embedding(timestep_embedding(torch.zeros(1, device=device), FREQ_DIM).to(dtype))
            ref_mod = self.shared_block_modulation(ref_vec).unflatten(-1, (6, -1))
            ref_out = [refs, ref_mod, ref_sizes]
        pieces = []
        ref_list = None if references is None else self.state.numbers(ref_sizes)
        calls = self.state.agreed_calls(lengths_list, ref_list, hw, device)
        for group in self.state.groups(lengths_list, ref_list, hw, calls):
            tables = self.state.tables(group, height, width, device, dtype)
            indices, valid = group.indices, None if tables.valid is None else tables.valid[:, hw:]
            rows = _without_padding(text[indices, :group.length], valid)
            refined = _without_padding(self.text_embedder(rows, tables.pe[:, hw:], mask=tables.text_mask), valid)
            if fold is not None:
                refined = refined * fold
            pieces.append((indices, torch.cat((video[indices], refined), 1)))
        hidden = _assemble(pieces, batch, hw + max(lengths_list))
        # The number of calls rides along with the sizes: the blocks, and their recomputation, make the same groups.
        sizes = torch.tensor([height, width, *([] if calls is None else [calls])], device=device)
        # The stream penalties' numbers ride the layers to the loss (utils/stream_loss.py). Tied to
        # hidden: with a stage cut right after this layer the vector is an output of its stage, and
        # DeepSpeed backpropagates every floating output, so it needs a graph.
        stream = [] if self.state.stream is None else [_tie(self.state.stream.new(hidden), hidden)]
        # The teacher velocity (training batches with [teacher] only) goes on to the loss, tied to
        # the stream like the stream vector: a floating tensor this stage outputs needs a graph.
        teacher = [_tie(t, hidden) for t in teacher]
        return make_contiguous(hidden, mod, head, lengths, sizes, *stream, *teacher, *ref_out)


class TransformerLayer(nn.Module):
    def __init__(self, block, block_idx, offloader, state, num_blocks):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader
        self.state = state
        self.transformer_options = {'total_blocks': num_blocks, 'block_type': 'single', 'block_index': block_idx}
        self._writes = None
        self._gates = None
        self._valid = None
        if state.stream is not None and state.stream.write_parts:
            # What a sublayer adds to the stream is its projection's output times its gate (ComfyUI's
            # Block.forward: gated_residual = addcmul(x, y, gate)). The projections are the modules
            # an adapter has wrapped by now, so the write includes the adapter's part.
            for part, name, gate in (('attn', 'o', 2), ('ffn', 'ffn_down', 5)):
                if part in state.stream.write_parts:
                    block.proj[name].register_forward_hook(self._write_tap(part, gate))

    def _write_tap(self, part, gate):
        def tap(module, inputs, output):
            if self._writes is None:
                return
            energy = channel_energy(_without_padding(output * self._gates[gate], self._valid))
            self._writes[part] = self._writes[part] + energy if part in self._writes else energy
        return tap

    def _gates_of(self, mod):
        """MOSSImage._forward's mod: six (batch, 1, dim) tensors, the two write gates folded as the stream is."""
        gates = mod.unsqueeze(2).unbind(1)
        if self.state.fold is not None:
            # The stream is carried at `fold` times its size: so is what the writes add to it.
            gates = (*gates[:2], gates[2] * self.state.fold, *gates[3:5], gates[5] * self.state.fold)
        return gates

    def _run_references(self, references, groups, tables_of):
        """(the reference stream after this block, {samples of a group: their keys and values for the main stream}).
        The references attend only to the others of their sample, as in ComfyUI's preprocess_refs. The write taps are
        off here (self._writes is None): the stream penalties read the main stream."""
        refs, ref_mod, _ = references
        cache = self.state.reference_cache
        if cache is not None and self.block_idx in cache:
            return refs, _regrouped(cache[self.block_idx], groups)
        gates = self._gates_of(ref_mod)
        kvs, out = {}, []
        for group in groups:
            indices = list(group.with_references)
            if not indices:
                continue
            tables = tables_of(group)
            rows = _select(refs, indices, group.reference_length)
            # A new tensor in every call: the block fills it in place and autograd follows that.
            kvs[group.with_references] = kv = rows.new_empty(rows.shape[0], 2, *rows.shape[1:])
            with fp8_training.attention_pass('references'):
                rows = self.block(rows, gates, tables.reference_pe, self.transformer_options, kv_out=kv,
                                  mask=tables.reference_mask)
            out.append((indices, _without_padding(rows, tables.reference_valid)))
        if len(out) == 1 and out[0][1].shape[:2] == refs.shape[:2]:
            refs = out[0][1]
        else:
            done = {i for indices, _ in out for i in indices}
            out += [([i], refs[i:i + 1]) for i in range(refs.shape[0]) if i not in done]
            refs = _assemble(out, *refs.shape[:2])
        if cache is not None:
            cache[self.block_idx] = kvs
        return refs, kvs

    def _reference_keys(self, group, kvs):
        """The references' keys and values for each sample of `group`; zeros, which its mask hides, for one without any."""
        indices = group.with_references
        if not indices:
            return None
        kv = kvs[indices]
        if len(indices) == len(group.indices):
            return kv
        rows = torch.tensor([group.indices.index(i) for i in indices], device=kv.device)
        return kv.new_zeros(len(group.indices), *kv.shape[1:]).index_copy(0, rows, kv)

    @property
    def batch_shared_inputs(self):
        # sizes, and the stream vector when there is one
        return (4,) if self.state is None or self.state.stream is None else (4, 5)

    def forward(self, inputs):
        hidden, mod, head, lengths, sizes, *extra = inputs
        extra, references = _split_references(extra, 3)
        layout = self.state.stream
        # What follows the stream vector (when there is one) is the teacher velocity, passed on untouched.
        if layout is not None and not extra:
            raise RuntimeError('stream_loss is on but the stream vector did not reach this layer')
        self.offloader.wait_for_block(self.block_idx)
        skipped = self.block_idx in self.state.skip_layers
        kvs = {}
        if not skipped or references is not None:
            height, width, *calls = self.state.numbers(sizes)
            hw = height * width
            groups = self.state.groups(self.state.numbers(lengths), None if references is None else self.state.numbers(references[-1]),
                                       hw, *calls)

            def tables_of(group):
                return self.state.tables(group, height, width, hidden.device, hidden.dtype)
        if references is not None:
            # A skipped block too: ComfyUI computes the references once, through every block.
            refs, kvs = self._run_references(references, groups, tables_of)
            references = (refs, *references[1:])
        if not skipped:
            # Training batches only: eval and sampling leave the vector as it is.
            penalized = layout is not None and self.training and not self.state.sampling
            batch, total = hidden.shape[:2]
            pieces = []
            self._writes = {} if penalized else None
            try:
                for group in groups:
                    indices, tables = group.indices, tables_of(group)
                    self._gates = self._gates_of(mod if len(indices) == batch else mod[indices])
                    self._valid = tables.valid
                    ref_kv = self._reference_keys(group, kvs)
                    with fp8_training.attention_pass('with references') if ref_kv is not None else nullcontext():
                        out = self.block(_select(hidden, indices, hw + group.length), self._gates, tables.pe,
                                         self.transformer_options, ref_kv=ref_kv, mask=tables.mask)
                    pieces.append((indices, _without_padding(out, tables.valid)))
                writes = self._writes
            finally:
                self._writes = self._gates = self._valid = None
            if len(groups) == 1 and hw + groups[0].length == total:
                hidden = pieces[0][1]
            else:
                hidden = _assemble(pieces, batch, total)
            if penalized:
                values = layout.block_values(self.block_idx, hidden, lengths + hw, writes, self.state.fold or 1.0)
                extra = [layout.add(extra[0], self.block_idx, values), *extra[1:]]
        self.offloader.submit_move_blocks_forward(self.block_idx)
        kept = 0 if layout is None else 1
        # Tied to this layer's output so the tensor has a graph through it, as the stream vector has.
        extra = [*extra[:kept], *[_tie(t, hidden) for t in extra[kept:]]]
        return make_contiguous(hidden, mod, head, lengths, sizes, *extra, *(references or ()))


class FinalLayer(nn.Module):
    def __init__(self, model, state=None):
        super().__init__()
        self.final_norm_video = model.final_norm_video
        self.final_linear_video = model.final_linear_video
        self.state = state

    @property
    def batch_shared_inputs(self):
        # sizes, and the stream vector when there is one
        return (4,) if self.state is None or self.state.stream is None else (4, 5)

    def forward(self, inputs):
        hidden, mod, head, lengths, sizes, *extra = inputs
        extra, references = _split_references(extra, 3)
        height, width, *_ = sizes.tolist() if self.state is None else self.state.numbers(sizes)
        shift, scale = head.unsqueeze(2).unbind(1)
        x = modulated_rms_norm(hidden[:, :height * width], self.final_norm_video, scale, shift)
        x = self.final_linear_video(x)
        out = x.transpose(1, 2).reshape(x.shape[0], -1, height, width)
        out = _tie(out, mod, *(references or ()))
        if extra and self.training and not self.state.sampling:
            # The training loss function adds the penalty formed from the stream vector and the term
            # formed from the teacher velocity; eval and sampling return the plain prediction.
            return (out, *extra)
        return out
