"""Decoding with a gradient: what the VAEs need for it."""

import contextlib
import functools
import threading
import types

import torch
from torch.utils.checkpoint import checkpoint

CHECKPOINTED = (
    'ResnetBlock', 'AttnBlock', 'Upsample', 'ResnetBlock2D', 'Upsample2D', 'Block', 'ViTBlock', 'TransformerBlock',
    # LTX-Video and LTX-2, HunyuanVideo, Cosmos.
    'ResnetBlock3D', 'DepthToSpaceUpsample', 'ResnetBlockCausal3D', 'UpsampleCausal3D', 'CausalResnetBlockFactorized3d',
    'CausalHybridUpsample3d',
    # Wan and Qwen-Image, which hand a cache of the frames before them along.
    'ResidualBlock', 'Resample', 'QwenImageResidualBlock', 'QwenImageResample',
)


def differentiable(module):
    """Change a ComfyUI VAE to operations that have a backward."""
    import comfy.ldm.minimax.vae
    for part in module.modules():
        # Fused kernels of comfy_kitchen, taken on the GPU below float32.
        if getattr(part, 'fused_norm', False):
            part.fused_norm = False
        if isinstance(part, comfy.ldm.minimax.vae.Attention):
            part.rms_rope = types.MethodType(_rms_rope, part)
        if isinstance(part, comfy.ldm.minimax.vae.MiniMaxH3VideoVAE):
            part._finalize_pixels = types.MethodType(_unclamped_pixels, part)
    return module


def _unclamped_pixels(self, part):
    like = {'device': part.device, 'dtype': torch.float32}
    return part * self.pixel_std.to(**like) + self.pixel_mean.to(**like)


def _kept():
    """The non-causal MiniMax decoder writes one block of frames after another into the same memory, which the backward needs as
    it was."""
    return torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t)


def _rms_rope(self, query, key, rotary):
    import comfy_kitchen as ck
    return ck.backends.eager.rope.rms_rope_split_half(query, key, rotary, self.qk_norm_scale.to(query.device),
                                                      epsilon=self.norm_q.eps, rot_dim=rotary.shape[-3] * 2)


def checkpoint_blocks(module):
    """Have the blocks of a decoder computed again in the backward instead of kept: the features at full resolution are most of
    the memory of a decode."""
    for part in module.modules():
        if type(part).__name__ in CHECKPOINTED:
            layers = sum(isinstance(layer, torch.nn.Conv3d) for layer in part.modules()) + 1
            stateful = [layer for layer in part.modules() if hasattr(layer, 'temporal_cache_state')]
            part.forward = functools.partial(_checkpointed, part.forward, layers, stateful)
    return module


def _checkpointed(forward, layers, stateful, *args, **kwargs):
    """layers: at most as many places of a cache of frames are the block's. stateful: its layers that keep frames by themselves."""
    if len(args) == 3 and isinstance(args[2], list) and torch.is_grad_enabled():
        if args[1] is None:
            # One picture: nothing is kept for a next frame.
            args = args[:1]
        elif isinstance(args[1], list):
            return _checkpointed_with_frames(forward, layers, *args, **kwargs)
    values = [*args, *kwargs.values()]
    # A list or a dictionary is something the block hands on by changing it.
    if not torch.is_grad_enabled() or any(isinstance(value, (list, dict)) and value for value in values) or not any(
            torch.is_tensor(value) and value.requires_grad for value in values):
        return forward(*args, **kwargs)
    # Those of LTX-Video may add noise.
    return checkpoint(_as_now(forward, stateful) if stateful else forward, *args, use_reentrant=False, **kwargs)


def _checkpointed_with_frames(forward, layers, x, cache, place, **kwargs):
    """A block of the Wan-like VAEs changes the list `cache` from place[0] on, and place. The second time it has to find both as they
    were."""
    start = place[0]
    before = cache[start:start + layers]

    def run(x, *before):
        mine, at = [None] * start + list(before), [start]
        x = forward(x, mine, at, **kwargs)
        return x, at[0], mine[start:]

    x, place[0], after = checkpoint(run, x, *before, use_reentrant=False)
    cache[start:start + layers] = after
    return x


def _states(parts):
    me = threading.get_ident()
    return [part.temporal_cache_state.get(me) for part in parts]


def _set_states(parts, states):
    me = threading.get_ident()
    for part, state in zip(parts, states):
        if state is None:
            part.temporal_cache_state.pop(me, None)
        else:
            part.temporal_cache_state[me] = state


def _as_now(forward, parts):
    """The layers of LTX-2's VAE keep the frames before them for the thread that runs them. The second time, in the backward, which
    may have a thread of its own, they find what they do now."""
    now, first = _states(parts), [True]

    def run(*args, **kwargs):
        if first:
            first.clear()
            return forward(*args, **kwargs)
        held = _states(parts)
        _set_states(parts, now)
        try:
            return forward(*args, **kwargs)
        finally:
            _set_states(parts, held)
    return run


def comfy_pixels(vae, latents):
    """What comfy.sd.VAE.decode gives, [B, (F,) H, W, 3], without its clamp."""
    module = vae.first_stage_model
    parameter = next(module.parameters())
    with _kept() if getattr(module, 'noncausal', False) else contextlib.nullcontext():
        images = module.decode(latents.to(parameter.device, parameter.dtype))
    # The MiniMax decoders gather the frames of a video in main memory.
    images = (images[0] if isinstance(images, (tuple, list)) else images).to(parameter.device)
    # Whether the network's pixels are in -1..1 or in 0..1.
    if float(vae.process_output(torch.zeros(1))) == 0.5:
        images = images.float() / 2 + 0.5
    return images.float().movedim(1, -1)[..., :3]
