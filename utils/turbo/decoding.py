"""Decoding with a gradient: what the VAEs need for it."""

import functools
import types

import torch
from torch.utils.checkpoint import checkpoint

# Blocks that keep nothing between calls. Those of the Wan-like VAEs hand a cache of the frames before them along.
CHECKPOINTED = ('ResnetBlock', 'AttnBlock', 'Upsample', 'ResnetBlock2D', 'Upsample2D', 'Block', 'ViTBlock', 'TransformerBlock')


def differentiable(module):
    """Change a ComfyUI VAE to operations that have a backward."""
    import comfy.ldm.minimax.vae
    for part in module.modules():
        # Fused kernels of comfy_kitchen, taken on the GPU below float32.
        if getattr(part, 'fused_norm', False):
            part.fused_norm = False
        if isinstance(part, comfy.ldm.minimax.vae.Attention):
            part.rms_rope = types.MethodType(_rms_rope, part)
    return module


def _rms_rope(self, query, key, rotary):
    import comfy_kitchen as ck
    return ck.backends.eager.rope.rms_rope_split_half(query, key, rotary, self.qk_norm_scale.to(query.device),
                                                      epsilon=self.norm_q.eps, rot_dim=rotary.shape[-3] * 2)


def checkpoint_blocks(module):
    """Have the blocks of a decoder computed again in the backward instead of kept: the features at full resolution are most of
    the memory of a decode."""
    for part in module.modules():
        if type(part).__name__ in CHECKPOINTED:
            part.forward = functools.partial(_checkpointed, part.forward)
    return module


def _checkpointed(forward, *args, **kwargs):
    values = [*args, *kwargs.values()]
    # A list or a dictionary is something the block hands on by changing it.
    if not torch.is_grad_enabled() or any(isinstance(value, (list, dict)) and value for value in values) or not any(
            torch.is_tensor(value) and value.requires_grad for value in values):
        return forward(*args, **kwargs)
    return checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)


def comfy_pixels(vae, latents):
    """What comfy.sd.VAE.decode gives, [B, (F,) H, W, 3], without its clamp."""
    module = vae.first_stage_model
    parameter = next(module.parameters())
    images = module.decode(latents.to(parameter.device, parameter.dtype))
    images = images[0] if isinstance(images, (tuple, list)) else images
    # Whether the network's pixels are in -1..1 or in 0..1.
    if float(vae.process_output(torch.zeros(1))) == 0.5:
        images = images.float() / 2 + 0.5
    return images.float().movedim(1, -1)[..., :3]
