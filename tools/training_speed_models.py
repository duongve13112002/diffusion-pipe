"""The networks of tools/check_training_speed.py: every model type of train.py, tiny or at the size of its release, with
random weights. Each goes through the pipeline's own prepare_inputs and to_layers, so the layers and what they receive are
those of a training run. The dimensions are the ones of the released configs; the line above each names where they are from.

No weights are read and nothing is downloaded.
"""

import contextlib
import copy
import importlib
import importlib.machinery
import json
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import utils.common  # noqa: F401  (claims the utils package before ComfyUI joins sys.path)

ROOT = Path(__file__).resolve().parents[1]
BF16 = torch.bfloat16


def as_in_training(device):
    """What train.py sets up before a model is imported. On the CPU also what makes the networks run as on a GPU."""
    utils.common.AUTOCAST_DTYPE = BF16
    on_cpu = torch.device(device).type == 'cpu'
    sys.path.append(str(ROOT / 'submodules' / 'ComfyUI'))
    if on_cpu:
        import comfy.cli_args
        comfy.cli_args.args.cpu = True
        torch.cuda.current_device = lambda: 0
    from utils.patches import apply_patches
    apply_patches()
    import comfy.model_management
    comfy.model_management.in_training = True
    if not on_cpu:
        return
    # ComfyUI picks another attention without CUDA. Its Flux-style blocks add in place to what a norm has saved, which works
    # where the autocast of the GPU gives the norm a copy.
    import comfy.ldm.modules.attention as attention
    attention.optimized_attention = attention.optimized_attention_masked = attention.attention_pytorch
    if not getattr(F.layer_norm, 'copies_its_input', False):
        norm = F.layer_norm

        def layer_norm(x, *args, **kwargs):
            return norm(x.clone(), *args, **kwargs)
        layer_norm.copies_its_input = True
        F.layer_norm = layer_norm


class Net:
    """layers: what the pipeline module gets. inputs: the features of one batch. blocks: [(the built blocks of one kind, how many
    the release has)]; a layer that holds none of them is in the model once."""

    def __init__(self, pipe, model, inputs, blocks=(), size=''):
        self.pipe, self.model, self.inputs, self.size = pipe, model, inputs, size
        self.blocks = [(list(built or ()), full) for built, full in blocks]
        self.layers = pipe.to_layers()
        for module in self.modules():
            module.train()   # as in a run; none has dropout

    def modules(self):
        return [layer for layer in self.layers if isinstance(layer, nn.Module)]

    def parameters(self):
        """Every parameter once, by a name that says where it is."""
        seen = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, nn.Module):
                for name, p in layer.named_parameters():
                    seen.setdefault(id(p), (f'{i}.{type(layer).__name__}.{name}', p))
        return dict(seen.values())

    def kind_of(self, layer):
        """The index in `blocks` of the kind of block this layer runs, or None."""
        inside = {id(m) for m in layer.modules()} if isinstance(layer, nn.Module) else ()
        for k, (built, _) in enumerate(self.blocks):
            if any(id(block) in inside for block in built):
                return k
        return None

    def parameter_count(self):
        """Of the whole model, from the blocks that were built."""
        total = 0
        for layer in self.layers:
            if isinstance(layer, nn.Module):
                kind = self.kind_of(layer)
                times = 1 if kind is None else self.blocks[kind][1] / len(self.blocks[kind][0])
                total += times * sum(p.numel() for p in layer.parameters())
        return round(total)


class Build:
    """What a builder asks for: tiny or real, on which device, how many blocks of each kind, how many samples in the real batch."""

    def __init__(self, real=False, device='cpu', dtype=None, real_blocks=2, whole=False, rows=1):
        self.real, self.device, self.whole, self.real_blocks = real, torch.device(device), whole, real_blocks
        self.dtype = dtype or (BF16 if real or self.device.type != 'cpu' else torch.float32)
        self.meta = self.device.type == 'meta'
        self.rows = self.pick(2, rows)

    def pick(self, tiny, real):
        return real if self.real else tiny

    def depth(self, full, tiny=3):
        if self.whole:
            return full
        return min(self.real_blocks, full) if self.real else tiny

    def make(self, cls, *args, dtype=None, **kwargs):
        """The network with random weights, on the device and in the dtype of the run."""
        with torch.device(self.device), contextlib.ExitStack() as stack:
            if self.real:   # not in float32 first: half of the memory while it is built
                before = torch.get_default_dtype()
                torch.set_default_dtype(BF16)
                stack.callback(torch.set_default_dtype, before)
            model = cls(*args, **kwargs)
        return self.randomize(cast_weights(model, dtype or self.dtype))

    def comfy(self, cls, **kwargs):
        import comfy.ops
        return self.on_the_device(lambda: cls(**kwargs, dtype=self.dtype, device=self.device, operations=comfy.ops.manual_cast))

    def on_the_device(self, make):
        """The network with random weights, with those layers too that ComfyUI makes without a device."""
        with torch.device(self.device):
            model = make()
        return self.randomize(model)

    def randomize(self, model):
        if self.meta:
            return model
        generator = torch.Generator(self.device).manual_seed(0)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not p.is_floating_point():
                    continue
                p.normal_(0.0, 0.1 if p.ndim == 1 else 0.02 if self.real else 0.05, generator=generator)
                if p.ndim == 1 and 'norm' in name:
                    p.add_(1.0)
        return model

    def latents(self, channels, tiny=(4, 6), real=(128, 128), frames=()):
        """[batch, channels, *frames, height, width]"""
        torch.manual_seed(1)
        tail = (*frames, *self.pick(tiny, real))
        return torch.randn(self.rows, channels, *tail)

    def lengths(self, real=200, tiny=(9, 5)):
        return self.pick(list(tiny), [max(1, real * part // 4) for part in ([4, 1, 3, 2] * self.rows)[:self.rows]])

    def words(self, width, real=200, tiny=(9, 5), extra=()):
        """[tokens, *extra, width] for each caption: as long as the caption, as most caches hold them."""
        return [torch.randn(n, *extra, width) for n in self.lengths(real, tiny)]

    def padded(self, width, length, real=200, tiny=(9, 5)):
        """(captions padded to a fixed length, their masks): as the caches of the models with a fixed length hold them."""
        lengths = self.lengths(real, tiny)
        mask = torch.arange(length)[None] < torch.tensor(lengths)[:, None]
        return torch.randn(len(lengths), length, width) * mask[..., None], mask.long()


def cast_weights(model, dtype):
    """The weights only: a table of rotary frequencies stays in the dtype its model made it in, as when a checkpoint is loaded."""
    for p in model.parameters():
        if p.is_floating_point():
            p.data = p.data.to(dtype)
    return model


class NoSwap:
    """The place of a ModelOffloader without block swapping."""

    def wait_for_block(self, i):
        pass

    def submit_move_blocks_forward(self, i):
        pass


def bare(cls, build, network, model_config=None, **attributes):
    """The pipeline without its checkpoint, VAE and text encoders."""
    pipe = cls.__new__(cls)
    pipe.config = {'model': model_config or {}, 'optimizer': {'lr': 1e-4}, 'reentrant_activation_checkpointing': False}
    offloader = NoSwap()
    vars(pipe).update(model_config=pipe.config['model'], dtype=build.dtype, transformer=network, diffusion_model=network, offloader=offloader,
                      offloader_double=offloader, offloader_single=offloader)
    vars(pipe).setdefault('diffusers_pipeline', types.SimpleNamespace())
    vars(pipe).update(attributes)
    return pipe


def batch(latents, **conds):
    return {'latents': latents, 'mask': None, 'caption': ['a cat'] * len(latents), **conds}


def pipeline(module, name):
    return getattr(importlib.import_module(f'models.{module}'), name)


def features(pipe, inputs, build, model):
    """What the layers get: prepare_inputs, with an empty tensor for None as the dataloader has it."""
    torch.manual_seed(2)
    made = [torch.tensor([]) if t is None else t for t in pipe.prepare_inputs(inputs)[0]]
    if build.device.type == 'cpu' and next(model.parameters()).dtype == BF16:
        made = [t.to(BF16) if t.is_floating_point() else t for t in made]   # what the autocast of the GPU does
    return tuple(t.to(build.device) for t in made)


def image_ids(bs, h, w, device, dtype):
    ids = torch.zeros(h, w, 3)
    ids[..., 1] += torch.arange(h)[:, None]
    ids[..., 2] += torch.arange(w)[None]
    return ids.reshape(h * w, 3).to(device, dtype)


def text_and_mask(build, width, real=200, tiny=(9, 5)):
    words = build.words(width, real, tiny)
    return {'text_embeds_0': words, 'attention_mask_0': [torch.ones(len(w), dtype=torch.long) for w in words]}


def sdpa_segments(q, k, v, ends_q, ends_k):
    """Attention within each segment of rows [N, heads, width]: what flash-attn's varlen functions compute."""
    starts = zip([0, *ends_q[:-1]], ends_q, [0, *ends_k[:-1]], ends_k)
    return torch.cat([F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], k[c:d].transpose(0, 1)[None], v[c:d].transpose(0, 1)[None])[0]
                      .transpose(0, 1) for a, b, c, d in starts])


def stand_in_flash_attn():
    """flash_attn on PyTorch's SDPA, for the models that import it whether it is installed or not."""
    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *args, **kwargs):
        # Fewer heads of k and v than of q share them, as in flash-attn.
        k, v = (t.repeat_interleave(q.shape[1] // t.shape[1], dim=1) for t in (k, v))
        return sdpa_segments(q, k, v, cu_seqlens_q.tolist()[1:], cu_seqlens_k.tolist()[1:])

    def varlen_qkv(qkv, cu_seqlens, max_seqlen, *args, **kwargs):
        return varlen(*qkv.unbind(1), cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)

    def func(q, k, v, *args, **kwargs):
        return F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)

    def unpad(rows, mask):
        """flash_attn.bert_padding: the rows [batch, tokens, ...] the mask keeps, one after the other."""
        lengths = mask.sum(-1, dtype=torch.int32)
        places = mask.flatten().nonzero().flatten()
        return rows.flatten(0, 1)[places], places, F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)), int(lengths.max())

    def pad(rows, places, batch, tokens):
        padded = rows.new_zeros(batch * tokens, *rows.shape[1:])
        return padded.index_copy(0, places, rows).unflatten(0, (batch, tokens))

    made = [types.ModuleType(name) for name in ('flash_attn', 'flash_attn.bert_padding', 'flash_attn.flash_attn_interface')]
    for module in made:
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        vars(module).update(flash_attn_func=func, flash_attn_varlen_func=varlen, flash_attn_varlen_qkvpacked_func=varlen_qkv,
                            pad_input=pad, unpad_input=unpad, index_first_axis=lambda rows, places: rows[places])
    return {module.__name__: module for module in made}


@contextlib.contextmanager
def flash_attn_importable(notes=None):
    """Lumina 2, HiDream, HunyuanImage and HunyuanVideo need flash_attn. Where it is not installed they get the stand-in, and `notes` a line."""
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        made = stand_in_flash_attn()
        sys.modules.update(made)
        if notes is not None:
            notes.append("flash_attn is not installed: PyTorch's SDPA in its place")
        try:
            yield
        finally:
            for name in made:
                sys.modules.pop(name, None)
        return
    yield


# diffusers FluxTransformer2DModel, whose defaults are FLUX.1 (configs/flux_dev_config.json has the guidance embedder)
def flux(build, notes):
    import diffusers
    tiny = dict(in_channels=64, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24, pooled_projection_dim=16,
                axes_dims_rope=(4, 6, 6))
    real = dict(in_channels=64, attention_head_dim=128, num_attention_heads=24, joint_attention_dim=4096, pooled_projection_dim=768,
                axes_dims_rope=(16, 56, 56))
    dims = build.pick(tiny, real)
    model = build.make(diffusers.FluxTransformer2DModel, patch_size=1, num_layers=build.depth(19), num_single_layers=build.depth(38),
                       guidance_embeds=True, **dims)
    pipe = bare(pipeline('flux', 'FluxPipeline'), build, model, {'guidance': 1.0}, is_flex2=False, _prepare_latent_image_ids=image_ids)
    latents = build.latents(16)
    inputs = batch(latents, clip_embed=torch.randn(len(latents), dims['pooled_projection_dim']),
                   t5_embed=torch.randn(len(latents), build.pick(9, 512), dims['joint_attention_dim']))
    return pipe, model, inputs, [(model.transformer_blocks, 19), (model.single_transformer_blocks, 38)]


# diffusers QwenImageTransformer2DModel, whose defaults are Qwen-Image (configs/qwen_image/transformer/config.json)
def qwen_image(build, notes):
    import diffusers
    module = importlib.import_module('models.qwen_image')
    tiny = dict(attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24, axes_dims_rope=(4, 6, 6))
    dims = build.pick(tiny, dict(attention_head_dim=128, num_attention_heads=24, joint_attention_dim=3584, axes_dims_rope=(16, 56, 56)))
    model = build.make(diffusers.QwenImageTransformer2DModel, patch_size=2, in_channels=64, out_channels=16, num_layers=build.depth(60), **dims)
    for block in model.transformer_blocks:
        block.attn.set_processor(module.QwenDoubleStreamAttnProcessor2_0())
    pipe = bare(module.QwenImagePipeline, build, model,
                _pack_latents=lambda x, b, c, h, w: x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, h * w // 4, 4 * c))
    return pipe, model, batch(build.latents(16, frames=(1,)), prompt_embeds=build.words(dims['joint_attention_dim'])), [(model.transformer_blocks, 60)]


# models/chroma.py chroma_params: Chroma1
def chroma(build, notes):
    module = importlib.import_module('models.chroma')
    tiny = dict(context_in_dim=24, hidden_size=64, num_heads=2, axes_dim=[8, 12, 12], approximator_in_dim=64, approximator_depth=1,
                approximator_hidden_size=32)
    params = {**vars(module.chroma_params), **build.pick(tiny, {}), 'depth': build.depth(19), 'depth_single_blocks': build.depth(38)}
    params['_use_compiled'] = False
    model = build.make(module.Chroma, type(module.chroma_params)(**params))
    pipe = bare(module.ChromaPipeline, build, model, _prepare_latent_image_ids=image_ids)
    text, mask = build.padded(params['context_in_dim'], build.pick(16, 512))
    return pipe, model, batch(build.latents(16), t5_embed=text, t5_attention_mask=mask), [(model.double_blocks, 19), (model.single_blocks, 38)]


# stabilityai/stable-diffusion-3.5-large transformer/config.json: 38 blocks of 38 heads of 64
def sd3(build, notes):
    import diffusers
    tiny = dict(attention_head_dim=8, num_attention_heads=4, joint_attention_dim=24, caption_projection_dim=32, pooled_projection_dim=16)
    real = dict(attention_head_dim=64, num_attention_heads=38, joint_attention_dim=4096, caption_projection_dim=2432, pooled_projection_dim=2048)
    dims = build.pick(tiny, real)
    model = build.make(diffusers.SD3Transformer2DModel, sample_size=128, patch_size=2, in_channels=16, out_channels=16,
                       num_layers=build.depth(38), pos_embed_max_size=192, qk_norm='rms_norm', **dims)
    pipe = bare(pipeline('sd3', 'SD3Pipeline'), build, model)
    latents = build.latents(16)
    rows, pooled, width = len(latents), dims['pooled_projection_dim'], dims['joint_attention_dim']
    tokens = build.pick(4, 77)
    inputs = batch(latents, prompt_embed=torch.randn(rows, tokens, build.pick(8, 768)), prompt_2_embed=torch.randn(rows, tokens, build.pick(8, 1280)),
                   pooled_prompt_embed=torch.randn(rows, pooled * 3 // 8), pooled_prompt_2_embed=torch.randn(rows, pooled - pooled * 3 // 8),
                   t5_prompt_embed=torch.randn(rows, build.pick(5, 256), width))
    # The last block leaves its text stream out.
    return pipe, model, inputs, [(model.transformer_blocks[:-1], 37)]


# configs/auraflow/transformer_config.json: AuraFlow 0.3
def auraflow(build, notes):
    import diffusers
    config = json.loads((ROOT / 'configs/auraflow/transformer_config.json').read_text())
    real = {k: v for k, v in config.items() if not k.startswith('_')}
    doubles, singles = real['num_mmdit_layers'], real['num_single_dit_layers']
    tiny = dict(sample_size=16, patch_size=2, in_channels=4, attention_head_dim=8, num_attention_heads=4, joint_attention_dim=24,
                caption_projection_dim=32, out_channels=4, pos_embed_max_size=64)
    dims = {**build.pick(tiny, real), 'num_mmdit_layers': build.depth(doubles), 'num_single_dit_layers': build.depth(singles)}
    model = build.make(diffusers.AuraFlowTransformer2DModel, **dims)
    pipe = bare(pipeline('auraflow', 'AuraFlowPipeline'), build, model)
    latents = build.latents(4)
    text = torch.randn(len(latents), build.pick(9, 256), dims['joint_attention_dim'])
    return pipe, model, batch(latents, prompt_embeds=text), [(model.joint_transformer_blocks, doubles), (model.single_transformer_blocks, singles)]


# stabilityai/stable-diffusion-xl-base-1.0: unet, text_encoder and text_encoder_2 config.json. No block is like the next: all of it is built.
def sdxl(build, notes):
    import diffusers
    import transformers
    tiny = dict(block_out_channels=(8, 16, 16), transformer_layers_per_block=(1, 1, 2), cross_attention_dim=16, attention_head_dim=2,
                norm_num_groups=4, addition_time_embed_dim=8, projection_class_embeddings_input_dim=8 * 6 + 8)
    real = dict(block_out_channels=(320, 640, 1280), transformer_layers_per_block=(1, 2, 10), cross_attention_dim=2048,
                attention_head_dim=(5, 10, 20), addition_time_embed_dim=256, projection_class_embeddings_input_dim=2816)
    unet = build.make(diffusers.UNet2DConditionModel, sample_size=128, in_channels=4, out_channels=4, layers_per_block=2,
                      down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D', 'CrossAttnDownBlock2D'),
                      up_block_types=('CrossAttnUpBlock2D', 'CrossAttnUpBlock2D', 'UpBlock2D'), addition_embed_type='text_time',
                      use_linear_projection=True, **build.pick(tiny, real))
    small = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, vocab_size=32, projection_dim=8)
    clip_l = dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12, projection_dim=768)
    big_g = dict(hidden_size=1280, intermediate_size=5120, num_hidden_layers=32, num_attention_heads=20, projection_dim=1280, hidden_act='gelu')
    encoders = [build.make(cls, transformers.CLIPTextConfig(**build.pick(small, dims))) for cls, dims in (
        (transformers.CLIPTextModel, clip_l), (transformers.CLIPTextModelWithProjection, big_g))]
    tokenizer = types.SimpleNamespace(bos_token_id=build.pick(30, 49406), eos_token_id=build.pick(31, 49407), pad_token_id=0, model_max_length=77)
    parts = types.SimpleNamespace(unet=unet, text_encoder=encoders[0], text_encoder_2=encoders[1], tokenizer=tokenizer, tokenizer_2=tokenizer,
                                  vae_scale_factor=8, scheduler=diffusers.DDPMScheduler())
    parts._get_add_time_ids = lambda *args, **kwargs: torch.tensor([[1024.0, 1024, 0, 0, 1024, 1024]])
    ids = torch.randint(1, 30, (build.rows, 75))
    # The attributes the pipeline has as properties, which read `parts`, are not set on it.
    pipe = pipeline('sdxl', 'SDXLPipeline').__new__(pipeline('sdxl', 'SDXLPipeline'))
    pipe.config = {'model': {}}
    vars(pipe).update(diffusers_pipeline=parts, model_config={}, v_pred=False, min_snr_gamma=None,
                      debiased_estimation_loss=None, _get_input_ids=lambda caption, tokenizer: ids)
    return pipe, nn.ModuleList([unet, *encoders]), batch(build.latents(4, tiny=(32, 32))), []


# submodules/LTX_Video/ltx_video/utils/diffusers_config_mapping.py OURS_TRANSFORMER_CONFIG; the 13B has 48 blocks of 32 heads of 128
def ltx_video(build, notes):
    module = importlib.import_module('models.ltx_video')
    tiny = dict(num_attention_heads=2, attention_head_dim=16, in_channels=16, out_channels=16, cross_attention_dim=32, caption_channels=24)
    real = dict(num_attention_heads=32, attention_head_dim=128, in_channels=128, out_channels=128, cross_attention_dim=4096, caption_channels=4096)
    dims = build.pick(tiny, real)
    model = build.make(module.Transformer3DModel, num_layers=build.depth(48), qk_norm='rms_norm', standardization_norm='rms_norm',
                       norm_elementwise_affine=False, attention_bias=True, activation_fn='gelu-approximate', positional_embedding_type='rope',
                       adaptive_norm='single_scale_shift', positional_embedding_theta=10000.0, positional_embedding_max_pos=[20, 2048, 2048],
                       timestep_scale_multiplier=1000, use_linear_projection=False, **dims)

    def conditioning(conditioning_items, init_latents, num_frames, height, width, **kwargs):
        b, _, f, h, w = init_latents.shape
        places = torch.stack(torch.meshgrid(torch.arange(f) * 8, torch.arange(h) * 32, torch.arange(w) * 32, indexing='ij')).flatten(1)
        return init_latents.flatten(2).transpose(1, 2), places[None].expand(b, -1, -1).float(), None, 0
    pipe = bare(module.LTXVideoPipeline, build, model, framerate=25, prepare_conditioning=conditioning,
                vae=types.SimpleNamespace(temporal_downscale_factor=8, spatial_downscale_factor=32))
    text, mask = build.padded(dims['caption_channels'], build.pick(16, 256))
    latents = build.latents(dims['in_channels'], real=(16, 24), frames=(build.pick(2, 7),))
    return pipe, model, batch(latents, prompt_embeds=text, prompt_attention_mask=mask), [(model.transformer_blocks, 48)]


# submodules/HunyuanVideo/hyvideo/modules/models.py HUNYUAN_VIDEO_CONFIG['HYVideo-T/2-cfgdistill']
def hunyuan_video(build, notes):
    with flash_attn_importable(notes):
        module = importlib.import_module('models.hunyuan_video')
    from hyvideo.modules import attenion
    if module._flash_attn_2_varlen is None:
        module._flash_attn_2_varlen = stand_in_flash_attn()['flash_attn'].flash_attn_varlen_func
    if build.device.type == 'cpu':
        lengths = attenion.get_cu_seqlens

        def on_the_cpu(mask, image_tokens):
            with cuda_is(torch.device('cpu')):
                return lengths(mask, image_tokens)
        module.get_cu_seqlens = on_the_cpu
    from hyvideo.modules.models import HYVideoDiffusionTransformer
    tiny = dict(hidden_size=32, heads_num=2, mlp_width_ratio=2.0, rope_dim_list=[4, 6, 6])
    dims = build.pick(tiny, dict(hidden_size=3072, heads_num=24, mlp_width_ratio=4.0, rope_dim_list=[16, 56, 56]))
    width, pooled = build.pick(24, 4096), build.pick(16, 768)
    settings = types.SimpleNamespace(text_states_dim=width, text_states_dim_2=pooled)
    model = build.make(HYVideoDiffusionTransformer, settings, patch_size=[1, 2, 2], in_channels=16, out_channels=16, guidance_embed=True,
                       mm_double_blocks_depth=build.depth(20), mm_single_blocks_depth=build.depth(40), **dims)
    pipe = bare(module.HunyuanVideoPipeline, build, model)
    text, mask = build.padded(width, build.pick(16, 256))
    latents = build.latents(16, real=(68, 120), frames=(build.pick(2, 5),))
    inputs = batch(latents, prompt_embeds_1=text, prompt_attention_mask_1=mask, prompt_embeds_2=torch.randn(len(latents), pooled))
    return pipe, model, inputs, [(model.double_blocks, 20), (model.single_blocks, 40)]


# submodules/HunyuanImage-2.1/hyimage/models/hunyuan/hunyuanimage_config.py; its VAE is 32x, so 2048 px have the 64x64 latents
def hunyuan_image(build, notes):
    with flash_attn_importable(notes):
        module = importlib.import_module('models.hunyuan_image')
    tiny = dict(in_channels=16, out_channels=16, hidden_size=32, heads_num=2, mlp_width_ratio=2.0, rope_dim_list=[8, 8], text_states_dim=24)
    real = dict(in_channels=64, out_channels=64, hidden_size=3584, heads_num=28, mlp_width_ratio=4.0, rope_dim_list=[64, 64], text_states_dim=3584)
    dims = build.pick(tiny, real)
    model = build.make(module.HYImageDiffusionTransformer, patch_size=[1, 1], guidance_embed=False, glyph_byT5_v2=True, dtype=BF16,
                       mm_double_blocks_depth=build.depth(20), mm_single_blocks_depth=build.depth(40), **dims)
    pipe = bare(module.HunyuanImagePipeline, build, model)
    inputs = batch(build.latents(dims['in_channels'], real=(64, 64)), text_emb=build.words(dims['text_states_dim']),
                   byt5_emb=build.words(1472, real=16, tiny=(3, 2)))
    return pipe, model, inputs, [(model.double_blocks, 20), (model.single_blocks, 40)]


# submodules/Lumina_2/models/model.py NextDiT_2B_GQA_patch2_Adaln_Refiner, with the arguments of models/lumina_2.py
def lumina_2(build, notes):
    with flash_attn_importable(notes):
        module = importlib.import_module('models.lumina_2')
    tiny = dict(dim=96, n_heads=4, n_kv_heads=2, multiple_of=16, cap_feat_dim=24, axes_dims=[8, 8, 8], axes_lens=[64, 64, 64])
    real = dict(dim=2304, n_heads=24, n_kv_heads=8, cap_feat_dim=2304, axes_dims=[32, 32, 32], axes_lens=[300, 512, 512])
    model = build.make(module.lumina_2_model.NextDiT, patch_size=2, in_channels=16, qk_norm=True, n_layers=build.depth(26),
                       n_refiner_layers=build.pick(1, 2), **build.pick(tiny, real))
    pipe = bare(module.Lumina2Pipeline, build, model)
    text, mask = build.padded(build.pick(24, 2304), build.pick(16, 256))
    return pipe, model, batch(build.latents(16), prompt_embeds=text, prompt_masks=mask), [(model.layers, 26)]


# ComfyUI's model_detection.py for OmniGen2, whose names are those of the submodule's OmniGen2Transformer2DModel
def omnigen2(build, notes):
    module = importlib.import_module('models.omnigen2')
    tiny = dict(hidden_size=96, num_refiner_layers=1, num_attention_heads=2, num_kv_heads=1, multiple_of=16, axes_dim_rope=(16, 16, 16),
                axes_lens=(64, 64, 64), text_feat_dim=24)
    real = dict(hidden_size=2520, num_refiner_layers=2, num_attention_heads=21, num_kv_heads=7, axes_dim_rope=(40, 40, 40),
                axes_lens=(1024, 1664, 1664), text_feat_dim=2048, ffn_dim_multiplier=None, timestep_scale=1000.0)
    model = build.make(module.OmniGen2Transformer2DModel, patch_size=2, in_channels=16, num_layers=build.depth(32), dtype=BF16,
                       **build.pick(tiny, real))
    from omnigen2.models.attention_processor import OmniGen2AttnProcessor
    if 'flash_attn' not in sys.modules:     # DeepSpeed and HunyuanImage have modules of that name, too
        for part in model.modules():
            if hasattr(part, 'processor'):
                part.processor = OmniGen2AttnProcessor()
    pipe = bare(module.OmniGen2Pipeline, build, model)
    text, mask = build.padded(build.pick(24, 2048), build.pick(16, 256))
    inputs = batch(build.latents(16), prompt_embeds=text, prompt_attention_mask=mask)
    return pipe, model, inputs, [(model.layers, 32)]


class LlamaRows(nn.Module):
    """In the place of HiDream's Llama 3.1 8B (32 GiB in float32), whose own time is in the part about the text encoders."""

    def __init__(self, layers, width, dtype):
        super().__init__()
        self.rows = nn.Embedding(32, width, dtype=dtype)
        self.layers = layers

    def forward(self, ids, attention_mask=None, output_hidden_states=True):
        rows = self.rows(ids % 32)
        return types.SimpleNamespace(hidden_states=(rows,) * (self.layers + 1))


# ComfyUI's model_detection.py for HiDream-I1
def hidream(build, notes):
    with flash_attn_importable(notes):
        module = importlib.import_module('models.hidream')
    tiny = dict(attention_head_dim=32, num_attention_heads=2, caption_channels=[24, 24], text_emb_dim=16, num_routed_experts=2,
                num_activated_experts=1, axes_dims_rope=(8, 12, 12), max_resolution=(16, 16))
    real = dict(attention_head_dim=128, num_attention_heads=20, caption_channels=[4096, 4096], text_emb_dim=2048, num_routed_experts=4,
                num_activated_experts=2, axes_dims_rope=(64, 32, 32), max_resolution=(128, 128))
    doubles, singles = build.depth(16), build.depth(32)
    # The layer of the Llama each block reads. The release has a projection of it for each of its 48 blocks.
    llama_layers = [min(i, 31) for i in range(48)] if build.real else [0, 1] * ((doubles + singles) // 2)
    model = build.make(module.HiDreamImageTransformer2DModel, patch_size=2, in_channels=16, out_channels=16, num_layers=doubles,
                       num_single_layers=singles, llama_layers=llama_layers, dtype=BF16, **build.pick(tiny, real))
    while len(model.caption_projection) <= len(llama_layers):
        model.caption_projection.insert(0, copy.deepcopy(model.caption_projection[0]))

    def tokenizer(caption, max_length=128, **kwargs):
        ids = torch.arange(build.pick(7, max_length)).expand(len(caption), -1) % 30
        return types.SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))
    tokenizer.model_max_length = 128
    width = build.pick(24, 4096)
    with torch.device(build.device):
        llama = LlamaRows(build.pick(2, 32), width, BF16)
    pipe = bare(module.HiDreamPipeline, build, model, diffusers_pipeline=types.SimpleNamespace(tokenizer_4=tokenizer), text_encoder_4=llama)
    latents, pooled = build.latents(16), build.pick(16, 2048)
    inputs = batch(latents, pooled_prompt_embeds_1=torch.randn(len(latents), pooled // 2), pooled_prompt_embeds_2=torch.randn(len(latents), pooled // 2),
                   t5_prompt_embeds=torch.randn(len(latents), build.pick(5, 128), width))
    return pipe, model, inputs, [(model.double_stream_blocks, 16), (model.single_stream_blocks, 32)]


def cosmos_modules(notes):
    """Cosmos 1 runs its attention in NVIDIA Transformer Engine. Where that is not installed its three functions are written in
    PyTorch here, and `notes` gets a line. Its loader, which needs more packages, is not used."""
    from diffusers import AutoencoderKL  # noqa: F401  (accelerate looks for the real transformer_engine while this loads)
    import models.wan.wan  # noqa: F401

    def module(name, **attributes):
        made = types.ModuleType(name)
        made.__spec__ = importlib.machinery.ModuleSpec(name, None)
        vars(made).update(attributes)
        sys.modules[name] = made
        return made
    try:
        import transformer_engine.pytorch  # noqa: F401
    except ImportError:
        attention = module('transformer_engine.pytorch.attention', DotProductAttention=DotProductAttention, apply_rotary_pos_emb=rotated)
        module('transformer_engine', pytorch=module('transformer_engine.pytorch', RMSNorm=RMSNorm, attention=attention))
        notes.append("transformer_engine is not installed: PyTorch's SDPA in its place")
    # An import of models.cosmos that failed leaves the package without its loader.
    if 'cosmos1.models.diffusion.inference.inference_utils' not in sys.modules:
        module('cosmos1.models.diffusion.inference', __path__=[])
        module('cosmos1.models.diffusion.inference.inference_utils', load_model_by_config=None)


class DotProductAttention(nn.Module):
    def __init__(self, heads, width, qkv_format='bshd', **_):
        super().__init__()
        self.to_heads_first = (1, 2, 0, 3) if qkv_format == 'sbhd' else (0, 2, 1, 3)
        self.back = (2, 0, 1, 3) if qkv_format == 'sbhd' else (0, 2, 1, 3)

    def forward(self, q, k, v, **_):
        out = F.scaled_dot_product_attention(*(t.permute(self.to_heads_first) for t in (q, k, v)))
        return out.permute(self.back).flatten(2).contiguous()


def rotated(x, angles, tensor_format='bshd', fused=True):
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


@contextlib.contextmanager
def cuda_is(device):
    """The .cuda() calls of code written for a GPU go to the device of this run."""
    if device.type == 'cuda':
        yield
        return
    saved = nn.Module.cuda, torch.Tensor.cuda, torch.cuda.current_device
    nn.Module.cuda = torch.Tensor.cuda = lambda self, *args, **kwargs: self.to(device)
    torch.cuda.current_device = lambda: device
    zeros = torch.zeros
    torch.zeros = lambda *args, **kwargs: zeros(*args, **{**kwargs, **({'device': device} if kwargs.get('device') == 'cuda' else {})})
    try:
        yield
    finally:
        nn.Module.cuda, torch.Tensor.cuda, torch.cuda.current_device = saved
        torch.zeros = zeros


# submodules/Cosmos/cosmos1/models/diffusion/config/base/net.py FADITV2Config (7B; the 14B has 36 blocks of 5120)
def cosmos(build, notes):
    sys.path.append(str(ROOT / 'submodules' / 'Cosmos'))
    cosmos_modules(notes)
    with cuda_is(build.device):
        module = importlib.import_module('models.cosmos')
        from cosmos1.models.diffusion.networks.general_dit import GeneralDIT
        tiny = dict(max_img_h=16, max_img_w=16, max_frames=8, model_channels=48, num_heads=2, crossattn_emb_channels=24, adaln_lora_dim=8)
        real = dict(max_img_h=240, max_img_w=240, max_frames=128, model_channels=4096, num_heads=32, crossattn_emb_channels=1024, adaln_lora_dim=256)
        model = build.make(GeneralDIT, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1, num_blocks=build.depth(28),
                           block_x_format='THWBD', pos_emb_cls='rope3d', pos_emb_learnable=False, affline_emb_norm=True, use_adaln_lora=True,
                           extra_per_block_abs_pos_emb=True, extra_per_block_abs_pos_emb_type='learnable', **build.pick(tiny, real))

    def scaling(sigma):
        total = sigma ** 2 + 0.25
        return 0.25 / total, 0.5 * sigma / total.sqrt(), 1 / total.sqrt(), sigma.log() / 4
    pipe = bare(module.CosmosPipeline, build, model, model=types.SimpleNamespace(scaling=scaling), vae=types.SimpleNamespace(spatial_compression=8))
    latents = build.latents(16, real=(88, 160), frames=(build.pick(2, 4),))
    inputs = batch(latents, prompt_embeds=torch.randn(len(latents), build.pick(9, 512), build.pick(24, 1024)))
    return pipe, model, inputs, [(list(model.blocks.values()), 28)]


def cosmos_predict2_like(real, full, kind, build, notes):
    """kind: 'cosmos_predict2', 'anima' (its llm_adapter) or 'anima_refiner' (its context refiner)."""
    module = importlib.import_module('models.cosmos_predict2')
    tiny = dict(max_img_h=32, max_img_w=32, max_frames=4, model_channels=64, num_heads=4, crossattn_emb_channels=96,
                adaln_lora_dim=16)
    real = dict(max_img_h=1024, max_img_w=1024, max_frames=128, crossattn_emb_channels=1024, adaln_lora_dim=256, pos_emb_interpolation='crop',
                min_fps=1, max_fps=30, extra_per_block_abs_pos_emb=False, rope_h_extrapolation_ratio=4.0, rope_w_extrapolation_ratio=4.0,
                rope_t_extrapolation_ratio=1.0, rope_enable_fps_modulation=False, **real)
    refiner = kind == 'anima_refiner'
    # Qwen3.5-2B (configs/qwen3_5_2b_base) feeds the refiner, Qwen3-0.6B the llm_adapter, T5-11B the first Cosmos-Predict2.
    text_width = build.pick(96, 2048 if refiner else 1024)
    more = dict(cap_feat_dim=text_width, n_refiner_layers=build.pick(1, 6)) if refiner else dict(use_llm_adapter=True) if kind == 'anima' else {}
    model = build.make(module.MiniTrainDIT, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1, concat_padding_mask=True,
                       pos_emb_cls='rope3d', pos_emb_learnable=True, use_adaln_lora=True, num_blocks=build.depth(full), **build.pick(tiny, real), **more)
    if kind == 'anima' and build.pick(True, False):
        # The model makes it in its real size only: 129M parameters.
        model.llm_adapter = build.make(importlib.import_module('models.llm_adapter').LLMAdapter, text_width, 96, 96, num_layers=2, num_heads=4, self_attn=True)
    pipe = bare(module.CosmosPredict2Pipeline, build, model, cache_text_embeddings=True, use_context_refiner=refiner, teacher=None, name=kind,
                llm_hidden_layer=None, multiscale_loss_weight=None, teacher_metrics=None, use_llm_adapter=kind == 'anima', **(dict(adapter_target_modules=['Block', 'ContextRefiner']) if refiner else {}))
    text, mask = build.padded(text_width, build.pick(16, 512))
    inputs = batch(build.latents(16, frames=(1,)), prompt_embeds=text, attn_mask=mask)
    if not refiner:
        inputs.update(t5_input_ids=torch.randint(1, 32000, mask.shape), t5_attn_mask=mask)
    return pipe, model, inputs, [(model.blocks, full)]


# models/cosmos_predict2.py get_dit_config
def cosmos_predict2(build, notes):
    return cosmos_predict2_like(dict(model_channels=2048, num_heads=16), 28, 'cosmos_predict2', build, notes)


def cosmos_predict2_14b(build, notes):
    return cosmos_predict2_like(dict(model_channels=5120, num_heads=40), 36, 'cosmos_predict2', build, notes)


def anima(build, notes):
    return cosmos_predict2_like(dict(model_channels=2048, num_heads=16), 28, 'anima', build, notes)


def anima_refiner(build, notes):
    return cosmos_predict2_like(dict(model_channels=2048, num_heads=16), 28, 'anima_refiner', build, notes)


def wan(model_type, config, in_dim=16, out_dim=16, size=(60, 104)):
    """models/wan/configs.py; the channels of config.json of each release"""
    def build_wan(build, notes):
        module = importlib.import_module('models.wan.wan')
        real = importlib.import_module('models.wan.configs').__dict__[config]
        full = real.num_layers
        dims = build.pick(dict(dim=48, ffn_dim=64, freq_dim=16, text_dim=24, num_heads=2, text_len=16),
                          dict(dim=real.dim, ffn_dim=real.ffn_dim, freq_dim=real.freq_dim, text_dim=4096, num_heads=real.num_heads, text_len=512))
        model = build.make(module.WanModel, model_type=model_type, patch_size=(1, 2, 2), in_dim=in_dim, out_dim=out_dim,
                           num_layers=build.depth(full), **dims)
        # Not a buffer: the constructor makes it on whatever device is the default, and in float64.
        model.freqs = wan_freqs(dims['dim'] // dims['num_heads'])
        pipe = bare(module.WanPipeline, build, model, model_type=model_type, cache_text_embeddings=True,
                    t_dist=torch.sigmoid(torch.linspace(-3, 3, 1000)))
        latents = build.latents(out_dim, real=size, frames=(build.pick(2, 5),))
        text, mask = build.padded(dims['text_dim'], dims['text_len'])
        inputs = batch(latents, text_embeddings=text, seq_lens=mask.sum(1))
        if in_dim > out_dim:
            inputs['y'] = torch.randn(len(latents), in_dim - out_dim - 4, *latents.shape[2:])
        if model_type in ('i2v', 'flf2v'):
            inputs['clip_context'] = torch.randn(len(latents), 257 * (2 if model_type == 'flf2v' else 1), 1280)
        return pipe, model, inputs, [(model.blocks, full)]
    return build_wan


def wan_freqs(d):
    from models.wan.model import rope_params
    return torch.cat([rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))], dim=1)


def flux2_like(real, full, dev, build, notes):
    from comfy.ldm.flux.model import Flux
    dims = build.pick(dict(context_in_dim=24, hidden_size=64, num_heads=2, axes_dim=[8, 8, 8, 8]), dict(axes_dim=[32, 32, 32, 32], **real))
    model = build.comfy(Flux, image_model='flux2', in_channels=128, out_channels=128, vec_in_dim=None, mlp_ratio=3.0, depth=build.depth(full[0]),
                        depth_single_blocks=build.depth(full[1]), theta=2000, patch_size=1, qkv_bias=False, guidance_embed=dev, txt_ids_dims=[3],
                        global_modulation=True, mlp_silu_act=True, ops_bias=False, default_ref_method='index', ref_index_scale=10.0, **dims)
    pipe = bare(pipeline('flux2', 'Flux2Pipeline'), build, model, is_32b=dev)
    # Its VAE is 16x: 1024 px have 64x64 latents.
    inputs = batch(build.latents(128, real=(64, 64)), text_embeds_0=torch.randn(build.rows, 512, dims['context_in_dim']))
    inputs['attention_mask_0'] = torch.stack([torch.arange(512) < n for n in build.lengths()])
    return pipe, model, inputs, [(model.double_blocks, full[0]), (model.single_blocks, full[1])]


# black-forest-labs/FLUX.2-dev and FLUX.2-klein transformer/config.json (diffusers Flux2Transformer2DModel has dev's as defaults)
def flux2_dev(build, notes):
    return flux2_like(dict(context_in_dim=15360, hidden_size=6144, num_heads=48), (8, 48), True, build, notes)


def flux2_klein_9b(build, notes):
    return flux2_like(dict(context_in_dim=12288, hidden_size=4096, num_heads=32), (8, 24), False, build, notes)


def flux2_klein_4b(build, notes):
    return flux2_like(dict(context_in_dim=7680, hidden_size=3072, num_heads=24), (5, 20), False, build, notes)


# ComfyUI's model_detection.py for Z-Image
def z_image(build, notes):
    from comfy.ldm.lumina.model import NextDiT
    tiny = dict(dim=256, n_refiner_layers=1, n_heads=2, n_kv_heads=2, multiple_of=16, ffn_dim_multiplier=1.0, cap_feat_dim=24)
    real = dict(dim=3840, n_refiner_layers=2, n_heads=30, n_kv_heads=30, ffn_dim_multiplier=8 / 3, cap_feat_dim=2560)
    model = build.comfy(NextDiT, patch_size=2, in_channels=16, n_layers=build.depth(30), qk_norm=True, axes_dims=(32, 48, 48),
                        axes_lens=(1536, 512, 512), rope_theta=256.0, z_image_modulation=True, time_scale=1000.0, pad_tokens_multiple=32,
                        **build.pick(tiny, real))
    pipe = bare(pipeline('z_image', 'ZImagePipeline'), build, model)
    return pipe, model, batch(build.latents(16), **text_and_mask(build, build.pick(24, 2560))), [(model.layers, 30)]


# The defaults of ComfyUI's SingleStreamDiT
def krea2(build, notes):
    from comfy.ldm.krea2.model import SingleStreamDiT
    tiny = dict(features=64, tdim=32, txtdim=16, heads=4, kvheads=2, multiplier=2, txtlayers=2, txtheads=2, txtkvheads=2, patch=2, channels=16)
    model = build.comfy(SingleStreamDiT, layers=build.depth(28), **build.pick(tiny, {}))
    pipe = bare(pipeline('krea2', 'Krea2Pipeline'), build, model)
    return pipe, model, batch(build.latents(16, frames=(1,)), **text_and_mask(build, build.pick(32, 2560 * 12))), [(model.blocks, 28)]


# The defaults of ComfyUI's ErnieImageModel; a 16x VAE
def ernie_image(build, notes):
    from comfy.ldm.ernie.model import ErnieImageModel
    tiny = dict(hidden_size=64, num_attention_heads=2, ffn_hidden_size=96, in_channels=32, out_channels=32, text_in_dim=24, rope_axes_dim=(8, 12, 12))
    model = build.comfy(ErnieImageModel, num_layers=build.depth(36), **build.pick(tiny, {}))
    pipe = bare(pipeline('ernie_image', 'ErnieImagePipeline'), build, model)
    inputs = batch(build.latents(build.pick(32, 128), real=(64, 64)), **text_and_mask(build, build.pick(24, 3072)))
    return pipe, model, inputs, [(model.layers, 36)]


# The defaults of ComfyUI's Ideogram4Transformer2DModel; Ideogram 4.6 has an input for reference images besides
def ideogram4_like(module, name, references, build):
    from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
    tiny = dict(num_attention_heads=2, attention_head_dim=32, intermediate_size=64, adaln_dim=16, llm_features_dim=24, mrope_section=(6, 5, 5))
    model = build.comfy(Ideogram4Transformer2DModel, in_channels=128, num_layers=build.depth(34), **build.pick(tiny, {}),
                        **(dict(ref_in_channels=512) if references else {}))
    pipe = bare(pipeline(module, name), build, model, {'timestep_sample_method': 'ideogram46'} if references else {}, spatial_compression=16)
    inputs = batch(build.latents(128, real=(64, 64)), **text_and_mask(build, build.pick(24, 53248)))
    if references:
        inputs['control_latents'] = [torch.randn(128, *build.pick((4, 2), (64, 64))) for _ in range(build.rows)]
    return pipe, model, inputs, [(model.layers, 34)]


def ideogram4(build, notes):
    return ideogram4_like('ideogram4', 'Ideogram4Pipeline', False, build)


def ideogram46(build, notes):
    return ideogram4_like('ideogram46', 'Ideogram46Pipeline', True, build)


# The defaults of ComfyUI's QwenImage21Transformer2DModel; a 16x VAE
def qwen_image21(build, notes):
    from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel
    tiny = dict(in_channels=32, out_channels=32, attention_head_dim=16, num_attention_heads=2, context_in_dim=24, mlp_ratio=3, axes_dims_rope=(4, 6, 6))
    model = build.comfy(QwenImage21Transformer2DModel, num_layers=build.depth(32), **build.pick(tiny, {}))
    pipe = bare(pipeline('qwen_image21', 'QwenImage21Pipeline'), build, model)
    inputs = batch(build.latents(build.pick(32, 64), real=(64, 64)), **text_and_mask(build, build.pick(24, 4096)))
    return pipe, model, inputs, [(model.transformer_blocks, 32)]


# ComfyUI's model_detection.py for HunyuanVideo 1.5 (diffusers HunyuanVideo15Transformer3DModel has the same); a 16x VAE
def hunyuan_video_15(build, notes):
    from comfy.ldm.hunyuan_video.model import HunyuanVideo
    tiny = dict(context_in_dim=24, hidden_size=64, mlp_ratio=2.0, num_heads=2, axes_dim=[8, 12, 12], vision_in_dim=None)
    real = dict(context_in_dim=3584, hidden_size=2048, mlp_ratio=4.0, num_heads=16, axes_dim=[16, 56, 56], vision_in_dim=1152)
    model = build.comfy(HunyuanVideo, in_channels=65, out_channels=32, vec_in_dim=None, depth=build.depth(54), depth_single_blocks=0, theta=256,
                        patch_size=[1, 1, 1], qkv_bias=True, guidance_embed=False, byt5=True, meanflow=False, use_cond_type_embedding=True,
                        meanflow_sum=False, **build.pick(tiny, real))
    pipe = bare(pipeline('hunyuan_video_15', 'HunyuanVideo15Pipeline'), build, model)
    words, letters = build.words(build.pick(24, 3584)), build.words(1472, real=16, tiny=(3, 2))
    inputs = batch(build.latents(32, real=(30, 53), frames=(build.pick(2, 5),)), text_embeds=words, byt5_embeds=letters,
                   attention_mask=[torch.ones(len(w), dtype=torch.bool) for w in words],
                   byt5_attention_mask=[torch.ones(len(w), dtype=torch.bool) for w in letters])
    return pipe, model, inputs, [(model.double_blocks, 54)]


# The defaults of ComfyUI's LTXAVModel (48 blocks, 4096 for the video, 2048 for the sound) with what LTX 2.3 has besides: diffusers'
# scripts/convert_ltx2_to_diffusers.py, version 2.3
def ltx2(build, notes):
    from comfy.ldm.lightricks.av_model import LTXAVModel
    tiny = dict(in_channels=16, cross_attention_dim=64, audio_cross_attention_dim=32, attention_head_dim=32, audio_attention_head_dim=16,
                num_attention_heads=2, audio_num_attention_heads=2, caption_channels=48, connector_attention_head_dim=32,
                connector_num_attention_heads=2, audio_connector_attention_head_dim=16, audio_connector_num_attention_heads=2, connector_num_layers=1)
    real = dict(in_channels=128, cross_attention_dim=4096, audio_cross_attention_dim=2048, attention_head_dim=128, audio_attention_head_dim=64,
                num_attention_heads=32, audio_num_attention_heads=32, caption_channels=3840 * 49, connector_attention_head_dim=128,
                connector_num_attention_heads=32, audio_connector_attention_head_dim=64, audio_connector_num_attention_heads=32,
                connector_num_layers=8, connector_apply_gated_attention=True)
    model = build.comfy(LTXAVModel, audio_in_channels=128, num_layers=build.depth(48), cross_attention_adaln=True, apply_gated_attention=True,
                        caption_proj_before_connector=True, caption_projection_first_linear=True, **build.pick(tiny, real))
    pipe = bare(pipeline('ltx2', 'LTX2Pipeline'), build, model, framerate=25)
    inputs = batch(build.latents(build.pick(16, 128), real=(16, 24), frames=(build.pick(2, 7),)), **text_and_mask(build, build.pick(48, 3840 * 49)))
    return pipe, model, inputs, [(model.transformer_blocks, 48)]


MINIMAX_TINY = dict(hidden_size=64, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32, ffn_hidden_size=96, text_dim=40,
                    timestep_input_dim=32, time_embed_hidden_size=48, time_embed_dim=32, rope_inv_freq_len=4)


def minimax_like(module, name, build, video=False, **real):
    """ComfyUI's MiniMaxH3Model: its defaults are MiniMax H3, and P-H3-Image has the same."""
    pipe_class = pipeline(module, name)     # installs the patches of the pipeline's blocks
    import comfy.latent_formats
    import comfy.ldm.minimax.model as minimax
    if module == 'minimax_h3_image':
        cls, real = minimax.MiniMaxH3ImageModel, dict(pdd_sigmas=[1.0, 0.0], pdd_steps=1)
    else:
        cls = minimax.MiniMaxH3Model
    model = build.comfy(cls, num_layers=build.depth(50), **build.pick(MINIMAX_TINY, {}), **real)
    bands = model.rope.inv_freq.shape[0]
    if not build.meta:
        model.rope.inv_freq.copy_(1.0 / 100.0 ** (torch.arange(bands, dtype=torch.float32) / bands))
    pipe = bare(pipe_class, build, model, cfg=1.0, latent_format=comfy.latent_formats.MiniMaxH3Video(), pdd_offsets=None, is_video_vae=video,
                edit_prompt_prefix=True)
    latents = build.latents(24, real=(48, 84) if video else (128, 128), frames=(build.pick(2, 5) if video else 1,))
    words = text_and_mask(build, build.pick(40, 5120))
    inputs = batch(latents, **words, token_tags_0=[torch.ones(len(w), dtype=torch.long) for w in words['text_embeds_0']])
    if video:
        inputs['audio_latents'] = [torch.randn(1, 32, 2, 3)] * len(latents)
    return pipe, model, inputs, [(model.blocks, 50)]


def minimax_h3(build, notes):
    return minimax_like('minimax_h3', 'MinimaxH3Pipeline', build, video=True)


def minimax_h3_image(build, notes):
    return minimax_like('minimax_h3_image', 'MiniMaxH3ImagePipeline', build)


def p_h3_image(build, notes):
    return minimax_like('p_h3_image', 'PH3ImagePipeline', build, sigma_shift_video=1.0, sigma_shift_audio=1.0)


# The defaults of ComfyUI's MOSSImage; a 16x VAE
def moss_image(build, notes):
    module = importlib.import_module('models.moss_image')
    from comfy.ldm.moss_image.model import MOSSImage
    tiny = dict(dim=64, ffn_dim=96, num_heads=2, text_dim=48)
    model = build.comfy(MOSSImage, num_layers=build.depth(module.RELEASED_NUM_LAYERS), **build.pick(tiny, {}))
    pipe = bare(module.MossImagePipeline, build, model, compute_dtype=build.dtype, text_dim=build.pick(48, 4096), overflow_warned=set(),
                on_caption_overflow='warn', cache_text_embeddings=True, distill=None, stream_metrics=None, stream_spec=None, clean_end_schedule=None,
                noise_sampler=module.NoiseLevelSampler('logit_normal', -1.09, 1.0, 1.0, 0.1, 1.0, 0.1, 0.9), training_step=1, training_epoch=1,
                layer_state=module.LayerState(model.rope, build.dtype))
    latents = build.latents(128, real=(64, 64))
    return pipe, model, batch(latents, prompt_embeds=build.words(build.pick(48, 4096))), [(model.layers, module.RELEASED_NUM_LAYERS)]


# submodules/iris-3b/src/iris3b/config.py: the defaults are Iris-3B. It works on pixels.
def iris(build, notes):
    module = importlib.import_module('models.iris')
    from iris3b.config import inference_config
    from iris3b.models.dit import IrisDiT
    tiny = dict(hidden_size=64, dual_depth=2, num_heads=4, num_kv_heads=2, patch_size=4, text_dim=32, text_len=16, text_lap_num_layers=3,
                text_lap_num_heads=4, adaln_zero_init=False, repa_layer=2, pixel=dict(hidden_size=8, attn_hidden_size=32, num_heads=4, depth=3))
    # The first dual_depth blocks have two streams, the others one.
    real = {} if build.whole or not build.real else dict(dual_depth=build.real_blocks, pixel=dict(depth=build.real_blocks))
    full = inference_config({'model': {}}).model
    depth = full.depth if build.whole else build.pick(4, 2 * build.real_blocks)
    if build.whole:
        tiny.update(dual_depth=full.dual_depth, pixel={**tiny['pixel'], 'depth': full.pixel.depth})
    raw = {'model': {**build.pick(tiny, real), 'depth': depth}, 'flow': {'shift': 3.0}}
    if not build.real:
        raw['text_encoder'] = dict(dim=32, max_length=16, hidden_layers=[1, 2, 4])
    config = inference_config(raw).model
    model = build.make(IrisDiT, config)
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / 'config.yaml').write_text(json.dumps(raw))
        pipe = module.IrisPipeline({'model': {'type': 'iris', 'transformer_path': folder, 'dtype': build.dtype, 'load_text_encoder': False,
                                              'cache_text_embeddings': True}, 'optimizer': {'lr': 1e-4}, 'reentrant_activation_checkpointing': False})
    pipe._finish_transformer(model)
    pixels = (torch.rand(build.rows, 3, *build.pick((16, 24), (1024, 1024))) * 255).to(torch.uint8)
    words = build.words(config.text_dim, extra=(config.text_lap_num_layers,))
    dual = config.dual_depth
    return pipe, model, batch(pixels, prompt_embeds=words), [
        (model.blocks[:dual], full.dual_depth), (model.blocks[dual:], full.depth - full.dual_depth), (model.pixel_blocks, full.pixel.depth)]


class Letters:
    """A tokenizer with one token per letter."""

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(c) % 500 for c in text]


BEERS_TINY = {
    'model_type': 'cheers_v2',
    'text_config': {'hidden_size': 64, 'intermediate_size': 96, 'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16,
                    'rope_scaling': {'mrope_interleaved': True, 'mrope_section': [3, 2, 3], 'rope_type': 'default'}},
    'vision_config': {'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 2, 'out_hidden_size': 64, 'num_position_embeddings': 16,
                      'deepstack_visual_indexes': [0]},
    'transfusion_config': {'adaln_dim': 32, 'frequency_embedding_size': 32, 'time_token_freq_dim': 16, 'low_num_layers': 1, 'high_num_layers': 1,
                           'high_embed_dim': 32, 'high_num_heads': 2, 'high_num_kv_heads': 2, 'high_post_num_layers': 1, 'hi_bottleneck_dim': 8},
}


# models/beers_modeling.py: the defaults are ernie-research/Beers (Qwen3-VL 4B and its heads). It works on pixels.
def beers(build, notes):
    module = importlib.import_module('models.beers')
    from models import beers_data, beers_modeling, beers_sequence
    raw = {**build.pick(BEERS_TINY, {'model_type': 'cheers_v2', 'text_config': {}, 'vision_config': {}, 'transfusion_config': {}})}
    full = beers_modeling.parse_config({'model_type': 'cheers_v2', 'text_config': {}, 'vision_config': {}, 'transfusion_config': {}}).text.num_hidden_layers
    raw['text_config'] = {**raw['text_config'], 'num_hidden_layers': build.depth(full)}
    config = beers_modeling.parse_config(raw)
    model = build.make(beers_modeling.BeersModel, config)
    pipe = bare(module.BeersPipeline, build, model, beers_config=config, encoder=beers_sequence.Encoder(Letters()), ce_chunk=4096, has_text_loss=False,
                build_settings=beers_data.BuildSettings(cfg_drop_rate=0.0), text_loss_weight=1.0)
    pixels = (torch.rand(build.rows, 3, *build.pick((64, 96), (1024, 1024))) * 255).to(torch.uint8)
    inputs = batch(pixels)
    inputs['caption'] = [('a cat ' * 40)[:n] for n in build.lengths()]
    return pipe, model, inputs, [(model.lm.layers, full)]


IMAGE, VIDEO = '1024x1024', '480x832, 17 frames'
# name: (builder, the size of the real run, billions of parameters its authors or its checkpoint state, or None)
MODELS = {
    'flux': (flux, IMAGE, 11.9),
    'flux2 dev': (flux2_dev, IMAGE, 32.2),
    'flux2 klein 9B': (flux2_klein_9b, IMAGE, 9.1),
    'flux2 klein 4B': (flux2_klein_4b, IMAGE, 3.9),
    'chroma': (chroma, IMAGE, 8.9),
    'qwen_image': (qwen_image, IMAGE, 20.4),
    'qwen_image21': (qwen_image21, IMAGE, None),
    'sd3': (sd3, IMAGE, 8.1),
    'auraflow': (auraflow, IMAGE, 6.8),
    'sdxl': (sdxl, IMAGE, 3.4),
    'hidream': (hidream, IMAGE, 17.1),
    'lumina_2': (lumina_2, IMAGE, 2.6),
    'omnigen2': (omnigen2, IMAGE, 4.0),
    'z_image': (z_image, IMAGE, 6.15),
    'hunyuan_image': (hunyuan_image, '2048x2048', 17.0),
    'cosmos_predict2 2B': (cosmos_predict2, IMAGE, 2.0),
    'cosmos_predict2 14B': (cosmos_predict2_14b, IMAGE, 14.3),
    'anima': (anima, IMAGE, 2.1),
    'anima_refiner': (anima_refiner, IMAGE, None),
    'ernie_image': (ernie_image, IMAGE, 8.0),
    'ideogram4': (ideogram4, IMAGE, 9.3),
    'ideogram46': (ideogram46, IMAGE + ' and a reference', 9.3),
    'krea2': (krea2, IMAGE, None),
    'moss_image': (moss_image, IMAGE, None),
    'minimax_h3_image': (minimax_h3_image, IMAGE, 33.0),
    'p_h3_image': (p_h3_image, IMAGE, None),
    'iris': (iris, IMAGE, 3.0),
    'beers': (beers, IMAGE, 4.5),
    'wan t2v 1.3B': (wan('t2v', 't2v_1_3B'), VIDEO, 1.42),
    'wan t2v 14B': (wan('t2v', 't2v_14B'), VIDEO, 14.3),
    'wan i2v 14B': (wan('i2v', 'i2v_14B', in_dim=36), VIDEO, 16.4),
    'wan flf2v 14B': (wan('flf2v', 'i2v_14B', in_dim=36), VIDEO, 16.4),
    'wan 2.2 i2v A14B': (wan('i2v_v2', 'i2v_A14B', in_dim=36), VIDEO, 14.3),
    'wan 2.2 ti2v 5B': (wan('ti2v', 'ti2v_5B', in_dim=48, out_dim=48, size=(44, 80)), '704x1280, 17 frames', 5.0),
    'hunyuan_video': (hunyuan_video, '544x960, 17 frames', 12.8),
    'hunyuan_video_15': (hunyuan_video_15, '480x848, 17 frames', 8.3),
    'ltx_video': (ltx_video, '512x768, 49 frames', 13.0),
    'ltx2': (ltx2, '512x768, 49 frames', 22.0),
    'cosmos': (cosmos, '704x1280, 25 frames', 7.0),
    'minimax_h3': (minimax_h3, '768x1344, 17 frames', None),
}


def build_net(name, notes=None, **settings):
    """settings: those of Build."""
    build = Build(**settings)
    make, size, _ = MODELS[name]
    pipe, model, inputs, blocks = make(build, notes if notes is not None else [])
    inputs = () if build.meta else features(pipe, inputs, build, model)
    return Net(pipe, model, inputs, blocks, size)


def build_batch(name, rows, real=True):
    """(the pipeline, a batch as the dataset gives it, its size): on the CPU, with a network that has no memory."""
    make, size, _ = MODELS[name]
    pipe, _, inputs, _ = make(Build(real=real, device='meta', rows=rows), [])
    return pipe, inputs, size


class Encoder:
    """One text encoder. encode(ids, mask) gives rows [captions, tokens, ...]. length: the fixed number of tokens its models pad
    to. trimmed: the tokens beyond the longest caption that still run now (None: the padding runs as before). left: padded on the
    left, so what is cut off is there."""

    def __init__(self, module, encode, vocab, layers, full, length, trimmed=None, left=False, kept=None):
        self.module, self.encode, self.vocab, self.layers, self.full = module, encode, vocab, layers, full
        self.length, self.trimmed, self.left, self.kept = length, trimmed, left, kept

    def weights(self):
        return sum(p.nbytes for p in self.module.parameters())


def few_layers(config, layers):
    """A transformers config with its first layers only."""
    for name in ('num_hidden_layers', 'num_layers'):
        if getattr(config, name, None) is not None:
            setattr(config, name, layers)
    if getattr(config, 'layer_types', None):
        config.layer_types = config.layer_types[:layers]
    return config


def hf_encoder(cls_name, config, **settings):
    """config(): (a transformers config of the release, its number of layers). settings: those of Encoder, and `all_layers`: the
    model reads every layer's output."""
    all_layers = settings.pop('all_layers', False)

    def make(build, layers):
        import transformers
        made = config(build.real)
        full = made.num_hidden_layers
        made = few_layers(made, min(layers or full, full))
        module = build.make(find_class(transformers, cls_name), made).eval().requires_grad_(False)

        def encode(ids, mask):
            out = module(input_ids=ids, attention_mask=mask, **({'output_hidden_states': True} if all_layers else {}))
            return torch.stack(out.hidden_states[1:], dim=0).transpose(0, 1) if all_layers else out[0]
        return Encoder(module, encode, made.vocab_size, made.num_hidden_layers, full, **settings)
    return make


def find_class(transformers, name):
    if hasattr(transformers, name):
        return getattr(transformers, name)
    from utils.delta_rule import patch_transformers
    patch_transformers()    # as models/cosmos_predict2.py does before it loads the refiner's Qwen3.5
    family = {'Qwen2_5_VLTextModel': 'qwen2_5_vl', 'Qwen3VLTextModel': 'qwen3_vl', 'Qwen3_5TextModel': 'qwen3_5'}[name]
    return getattr(importlib.import_module(f'transformers.models.{family}.modeling_{family}'), name)


SMALL = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
SMALL_T5 = dict(d_model=64, d_kv=16, d_ff=128, num_layers=4, num_heads=4)


def released(folder, small):
    """The text config of configs/<folder>/config.json."""
    def config(real):
        import transformers
        made = transformers.AutoConfig.from_pretrained(str(ROOT / 'configs' / folder), local_files_only=True)
        made = made.get_text_config()
        for name, value in ({} if real else small).items():
            setattr(made, name, value)
        if not real and getattr(made, 'layer_types', None):
            made.layer_types = made.layer_types[:4]
        return made
    return config


def named(config_name, small, **real):
    def config(is_real):
        import transformers
        return getattr(transformers, config_name)(**(real if is_real else {**real, **small}))
    return config


# google/t5-v1_1-xxl config.json
T5_XXL = named('T5Config', SMALL_T5, d_model=4096, d_kv=64, d_ff=10240, num_layers=24, num_heads=64, vocab_size=32128, feed_forward_proj='gated-gelu')


def wan_umt5(build, layers):
    """Wan's own UMT5-XXL (models/wan/t5.py)"""
    t5 = importlib.import_module('models.wan.t5')
    small = dict(dim=64, dim_attn=64, dim_ffn=128, num_heads=4, vocab_size=1000)
    full = build.pick(4, 24)
    module = build.make(t5.umt5_xxl, encoder_only=True, device=build.device, encoder_layers=min(layers or full, full), **build.pick(small, {})).eval().requires_grad_(False)
    return Encoder(module, module, build.pick(1000, 256384), len(module.blocks), full, length=512, trimmed=0, kept=True)


def comfy_encoder(module_name, cls_name, small, **settings):
    """The defaults of ComfyUI's classes are the releases. They run through CaptionGroups (utils/text_encoding.py)."""
    def make(build, layers):
        import comfy.ops
        import models.base  # noqa: F401  (its patches of ComfyUI's text encoders)
        cls = getattr(importlib.import_module(module_name), cls_name) if isinstance(cls_name, str) else cls_name()

        dims = build.pick(dict(vocab_size=1000, **small), {})
        config = cls(dims, build.dtype, 'meta', comfy.ops.manual_cast).model.config
        full, vocab = config.num_hidden_layers, config.vocab_size
        more = {}
        if getattr(config, 'layer_types', None):
            more['layer_types'] = config.layer_types[:layers or full]
        dims = {**dims, 'num_hidden_layers': min(layers or full, full), **more}
        module = build.on_the_device(lambda: cls(dims, build.dtype, build.device, comfy.ops.manual_cast)).eval().requires_grad_(False)

        def encode(ids, mask):
            # As the pipelines call it: ComfyUI computes in float32, the autocast around it brings that to bf16.
            with torch.autocast('cuda', dtype=BF16, enabled=build.device.type == 'cuda' and build.dtype == BF16):
                embeds = module.model.embed_tokens(ids, out_dtype=torch.float32)
                return module(None, attention_mask=mask, embeds=embeds, dtype=torch.float32)[0]
        return Encoder(module, encode, vocab, min(layers or full, full), full, **settings)
    return make


COMFY_SMALL = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
QWEN35_SMALL = dict(COMFY_SMALL, num_key_value_heads=1, num_attention_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
                    linear_key_head_dim=16, linear_value_head_dim=16, lm_head=False, layer_types=['linear_attention'] * 3 + ['full_attention'])


def qwen3vl_32b():
    from comfy.text_encoders import llama, minimax

    class TextOnly(minimax.MiniMaxQwen3VL):
        """Without the vision tower, which no caption goes through."""

        def __init__(self, config, dtype, device, operations):
            nn.Module.__init__(self)
            config = llama.Qwen3VL_32BConfig(**config)
            self.num_layers = config.num_hidden_layers
            self.model = llama.Llama2_(config, device=device, dtype=dtype, ops=operations)
            self.dtype = dtype
    return TextOnly


LLAMA = 'comfy.text_encoders.llama'
# name, its models: builder(Build, how many layers or None for all of them)
ENCODERS = {
    'T5-XXL (Flux, Chroma, SD3, LTX-Video, Cosmos, HiDream)': hf_encoder('T5EncoderModel', T5_XXL, length=512, trimmed=1),
    'T5-11B (Cosmos-Predict2)': hf_encoder('T5EncoderModel', released('t5_old', SMALL_T5), length=512, trimmed=0, kept=True),
    'UMT5-XXL (Wan)': wan_umt5,
    'Pile-T5-XL (AuraFlow)': hf_encoder('UMT5EncoderModel', released('auraflow/text_encoder', SMALL_T5), length=256, trimmed=0),
    'Qwen3-0.6B (Anima)': hf_encoder('Qwen3Model', released('qwen3_06b', SMALL), length=512, trimmed=0, kept=True),
    'Qwen3.5-2B (Anima refiner)': hf_encoder('Qwen3_5TextModel', released('qwen3_5_2b_base', dict(
        SMALL, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        rope_parameters=dict(rope_type='default', rope_theta=1e7, partial_rotary_factor=1.0, mrope_section=[4, 2, 2], mrope_interleaved=True))),
        length=512, trimmed=0, kept=True),
    'Gemma2-2B (Lumina 2)': hf_encoder('Gemma2Model', released('gemma_2_2b', SMALL), length=256, trimmed=0),
    'Qwen2.5-VL-7B (Qwen-Image, HunyuanImage; OmniGen2 has the 3B)': hf_encoder('Qwen2_5_VLTextModel', released('qwen_image/text_encoder', dict(
        SMALL, rope_parameters=dict(rope_type='default', rope_theta=1e6, mrope_section=[2, 3, 3]))), length=512, trimmed=0),
    'Qwen3-VL-4B (Iris)': hf_encoder('Qwen3VLTextModel', released('qwen3_vl_4b_instruct', dict(
        SMALL, rope_parameters=dict(rope_type='default', rope_theta=5e6, mrope_section=[4, 2, 2]))), length=300, trimmed=0, kept=True),
    # meta-llama/Llama-3.1-8B-Instruct config.json; HiDream reads every layer of all 128 tokens
    'Llama-3.1-8B (HiDream)': hf_encoder('LlamaModel', named(
        'LlamaConfig', SMALL, vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32,
        num_key_value_heads=8, rope_theta=500000.0), length=128, kept='padding too', all_layers=True),
    # openai/clip-vit-large-patch14 config.json
    'CLIP-L (Flux, SD3, SDXL, HiDream, HunyuanVideo)': hf_encoder('CLIPTextModel', named(
        'CLIPTextConfig', dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4), hidden_size=768,
        intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12, vocab_size=49408, max_position_embeddings=77), length=77),
    'ByT5-small (HunyuanImage, HunyuanVideo 1.5)': hf_encoder('T5EncoderModel', released('hunyuan_image/byt5-small', SMALL_T5), length=128),
    'Qwen3.5-9B (MOSS-Image)': comfy_encoder('models.moss_image', 'Qwen35TextOnly', QWEN35_SMALL, length=1024),
    'Qwen3-4B (Z-Image, FLUX.2 klein 4B)': comfy_encoder(LLAMA, 'Qwen3_4B', COMFY_SMALL, length=512),
    'Qwen3-8B (FLUX.2 klein 9B; Ideogram 4 and Qwen-Image 2.1 have its VL)': comfy_encoder(LLAMA, 'Qwen3_8B', COMFY_SMALL, length=512),
    'Mistral Small 24B (FLUX.2 dev)': comfy_encoder(LLAMA, 'Mistral3Small24B', COMFY_SMALL, length=512),
    'Ministral 3B (ERNIE-Image)': comfy_encoder(LLAMA, 'Ministral3_3B', COMFY_SMALL, length=512),
    'Gemma3-12B (LTX 2.3)': comfy_encoder(LLAMA, 'Gemma3_12B', COMFY_SMALL, length=1024, trimmed=0, left=True),
    'Qwen2.5-VL-7B of ComfyUI (HunyuanVideo 1.5)': comfy_encoder(LLAMA, 'Qwen25_7BVLI', dict(COMFY_SMALL, hidden_size=512), length=1000),
    'Qwen3-VL-32B (MiniMax-H3 and the H3 images)': comfy_encoder(LLAMA, qwen3vl_32b, COMFY_SMALL, length=1024),
}


def build_encoder(name, layers=None, **settings):
    build = Build(**settings)
    return ENCODERS[name](build, layers)
