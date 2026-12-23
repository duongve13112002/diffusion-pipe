import os
import sys
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, make_contiguous
from utils.common import AUTOCAST_DTYPE, get_lin_function, is_main_process, time_shift, warn_ignored
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.ldm.common_dit
from comfy.text_encoders.llama import precompute_freqs_cis
from comfy.ldm.ideogram4.model import _split_half_rope_matrix


SEQUENCE_PADDING_INDICATOR = -1
IMAGE_POSITION_OFFSET = 65536
AE_CHANNELS = 32
PATCH_SIZE = 2


class Ideogram4Pipeline(ComfyPipeline):
    name = 'ideogram4'
    turbo_head = ('final_layer.linear', 'final_layer.adaln_modulation')
    turbo_head_pixels_first = True
    turbo_head_unfold = 2
    official_max_text_tokens = 2048
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['Ideogram4TransformerBlock']
    keep_in_high_precision = ['input_proj', 'llm_cond_norm', 'llm_cond_proj', 't_embedding', 'adaln_proj', 'embed_image_indicator', 'final_layer', 'mlp_in']
    spatial_compression = 16
    channels = 128
    # JSON prompt captions (ComfyUI's BuildJsonPromptIdeogram schema) get their boxes rewritten
    # per bucket: see utils/layout_captions.py.
    layout_caption_format = 'ideogram4'

    # Per-component learning rates of [model]: the parameters whose name has the segment, and the keys an adapter leaves
    # without effect (its base weights are frozen; only the blocks carry the adapter).
    LR_COMPONENTS = {
        'blocks_lr': ('layers',),
        'text_projection_lr': ('llm_cond_norm', 'llm_cond_proj'),
        'patch_embed_lr': ('input_proj',),
        'reference_lr': ('ref_latent_proj', 'reference_latent_indicator'),
        'head_lr': ('final_layer',),
    }
    FROZEN_WITH_ADAPTER = ('text_projection_lr', 'patch_embed_lr', 'reference_lr', 'head_lr')

    # ComfyUI takes the unconditional half of its guidance (7) from a second model, which a run does not have.
    preview_defaults = {'steps': 20}
    preview_unused = ('guidance', 'shift')

    def preview_sigmas(self, sample):
        """ComfyUI's Ideogram4Scheduler at its defaults."""
        from models.ideogram46 import ideogram46_sigmas
        return ideogram46_sigmas(sample['steps'], sample['width'], sample['height'], 0.0, 1.75, 0.5)[:-1].tolist()

    turbo_comfyui_scheduler = 'Ideogram4Scheduler (mu 0, std 1.75, alpha 0.5)'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.refuse_unsupported_checkpoint()
        self.check_lr_keys()
        self.latent_format = comfy.latent_formats.Flux2()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def check_lr_keys(self):
        for key in self.LR_COMPONENTS:
            if key in self.model_config and (not isinstance(self.model_config[key], (int, float)) or self.model_config[key] < 0):
                raise ValueError(f'[model] {key} must be a learning rate (0 freezes the component), got {self.model_config[key]!r}')
        if not self.takes_references and 'reference_lr' in self.model_config:
            warn_ignored('[model] reference_lr is ignored: Ideogram 4 has no reference-image path (type = ideogram46 has).')
        if 'adapter' in self.config and (keys := [k for k in self.FROZEN_WITH_ADAPTER if k in self.model_config]):
            warn_ignored(f'[model] {", ".join(keys)} are ignored: they set the learning rate of weights an adapter leaves '
                         'frozen (blocks_lr does apply).')

    def get_param_groups(self, parameters):
        if not any(key in self.model_config for key in self.LR_COMPONENTS):
            return super().get_param_groups(parameters)
        lr = self.config['optimizer']['lr']
        lrs = {key: self.model_config.get(key, lr) for key in self.LR_COMPONENTS}
        groups = {key: [] for key in lrs}
        other = []
        for p in parameters:
            segments = p.original_name.split('.')
            key = next((k for k, names in self.LR_COMPONENTS.items() if any(n in segments for n in names)), None)
            (groups[key] if key else other).append(p)
        param_groups = []
        for key, params in groups.items():
            if lrs[key] == 0:
                for p in params:
                    p.requires_grad_(False)
            elif params:
                param_groups.append({'params': params, 'lr': lrs[key]})
        if other:
            param_groups.append({'params': other, 'lr': lr})
        if is_main_process():
            print(f'{self.name} param groups: ' + ', '.join(f'{k}: {len(v)} tensors @ lr={lrs[k]}' for k, v in groups.items() if v))
        return param_groups

    # True for Ideogram 4.6 (models/ideogram46.py), whose checkpoint has the reference path; the other refuses it.
    takes_references = False

    def unsupported_checkpoint(self, shapes, metadata):
        has_references = 'ref_latent_proj.weight' in shapes
        if has_references and not self.takes_references:
            return ("this is an Ideogram 4.6 checkpoint (it has ref_latent_proj, the reference-image path): "
                    "train it with type = 'ideogram46'")
        if not has_references and self.takes_references:
            return ("this is not an Ideogram 4.6 checkpoint (it has no ref_latent_proj, the reference-image path): "
                    "an Ideogram 4 checkpoint trains with type = 'ideogram4'")
        return None

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        for i, block in enumerate(diffusion_model.layers):
            layers.append(TransformerLayer(block, i, self.offloader))
        layers.append(FinalLayer(diffusion_model))
        return layers

    # def to_layers(self):
    #     return [Wrapper(self.diffusion_model)]

    def get_conds(self, inputs):
        text_embeds = inputs['text_embeds_0']
        attention_mask = inputs['attention_mask_0']
        # text embeds are variable length
        max_seq_len = max([e.size(0) for e in text_embeds])
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in text_embeds]
        )
        attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attention_mask]
        )
        assert text_embeds.shape[:2] == attention_mask.shape[:2]
        attention_mask = attention_mask.to(torch.bool)
        return text_embeds, attention_mask

    def sample_timesteps(self, bs, h, w, device, timestep_quantile=None):
        """The noise level of each sample (1 = pure noise); h, w the latent's size."""
        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=device))
        else:
            t = dist.sample((bs,)).to(device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)
        return t

    def reference_inputs(self, inputs, bs, device):
        """What the layers take after the text for a batch's reference images (none for Ideogram 4)."""
        return ()

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        mask = inputs['mask']

        conds = self.get_conds(inputs)

        bs, c, h, w = latents.shape
        device = latents.device

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension

        t = self.sample_timesteps(bs, h, w, device, timestep_quantile)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        return (noisy_latents, t, *conds, *self.reference_inputs(inputs, bs, device)), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.layers
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.layers = None
        diffusion_model.to('cuda')
        diffusion_model.layers = blocks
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


def ref_to_tokens(ref):
    """One reference latent [C, h, w] (ComfyUI's packed 128-channel layout at 1/16 of the pixels) -> ([N, 512] tokens,
    (grid height, grid width)): a token is a 4x4 patch of the /8 VAE latent, 2x2 cells of the packed one, laid out
    (patch row, patch col, c) exactly as Ideogram4Transformer2DModel._ref_to_tokens lays it out (an odd side is
    padded as it pads it)."""
    ref = comfy.ldm.common_dit.pad_to_patch_size(ref[None], (2, 2))
    _, c, h, w = ref.shape
    ref = ref.view(1, AE_CHANNELS, PATCH_SIZE, PATCH_SIZE, h // 2, 2, w // 2, 2)
    ref = ref.permute(0, 4, 6, 5, 2, 7, 3, 1)
    return ref.reshape((h // 2) * (w // 2), c * 4), (h // 2, w // 2)


def reference_position_ids(grids, start):
    """(t, h, w) positions of one sample's reference tokens: each grid starts one position past the previous grid's
    extent, the first at `start` (right after the sample's text), as Ideogram4Transformer2DModel._forward places them."""
    blocks = []
    for gh, gw in grids:
        h_idx = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        w_idx = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + start)
        start += max(gh, gw) + 1
    return torch.cat(blocks)


class InitialLayer(nn.Module):
    """The packed sequence [text, references, image] of ComfyUI's Ideogram4Transformer._backbone, for a batch whose
    samples may have text of different lengths and (Ideogram 4.6) references of different sizes: the shorter ones are
    padded, each padding in a segment of its own that nothing else attends to."""

    def __init__(self, model):
        super().__init__()
        self.input_proj = model.input_proj
        self.t_embedding = model.t_embedding
        self.adaln_proj = model.adaln_proj
        self.llm_cond_norm = model.llm_cond_norm
        self.llm_cond_proj = model.llm_cond_proj
        self.embed_image_indicator = model.embed_image_indicator
        self.ref_latent_proj = model.ref_latent_proj
        self.reference_latent_indicator = model.reference_latent_indicator
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    # Must NOT use autocast here or model output is so degraded it can't gen a coherent image.
    @torch.compiler.disable
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        # (image latents, timesteps, text features, text mask[, reference tokens [B, R, 512], reference grids [B, N, 2]])
        x_chunk, timesteps, context_chunk, text_mask, *refs = inputs
        t = 1.0 - timesteps
        B, c, gh, gw = x_chunk.shape
        device = x_chunk.device
        img_tokens = self._img_to_tokens(x_chunk)
        L_img = img_tokens.shape[1]
        L_text = context_chunk.shape[1]
        text_valid = text_mask.to(torch.bool)
        text_m = text_valid.to(x_chunk.dtype).unsqueeze(-1)

        t_cond = self.t_embedding(t, dtype=x_chunk.dtype)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))

        parts = [self.llm_cond_proj(self.llm_cond_norm(context_chunk * text_m)) * text_m]
        R = 0
        ref_valid = None
        if refs:
            if self.ref_latent_proj is None:
                raise ValueError('this checkpoint has no reference path (ref_latent_proj): it is not an Ideogram 4.6 checkpoint')
            ref_tokens, ref_grids = refs
            R = ref_tokens.shape[1]
            counts = (ref_grids[..., 0] * ref_grids[..., 1]).sum(dim=1)
            ref_valid = torch.arange(R, device=device).unsqueeze(0) < counts.unsqueeze(1)
            ref_m = ref_valid.to(x_chunk.dtype).unsqueeze(-1)
            parts.append(self.ref_latent_proj(ref_tokens.to(x_chunk.dtype) * ref_m) * ref_m)
        parts.append(self.input_proj(img_tokens))
        h = torch.cat(parts, dim=1)
        L_cond = L_text + R
        L = L_cond + L_img

        is_image = torch.zeros(L, dtype=torch.long, device=device)
        is_image[L_cond:] = 1
        h = h + self.embed_image_indicator(is_image, out_dtype=h.dtype)
        if self.reference_latent_indicator is not None:
            # Ideogram 4.6 adds it to every token, index 0 off the references, also in a batch without any
            is_ref = torch.zeros(B, L, dtype=torch.long, device=device)
            if refs:
                is_ref[:, L_text:L_cond] = ref_valid.long()
            h = h + self.reference_latent_indicator(is_ref, out_dtype=h.dtype)

        # Qwen3-VL interleaved MRoPE. Text sits at 0, 1, 2, ...; the image on its own grid far from the text; a sample's
        # references right after its own text, so with references the positions differ per sample.
        image_pos = self._grid_position_ids(gh, gw, IMAGE_POSITION_OFFSET, device)
        text_pos = torch.arange(L_text, device=device).view(-1, 1).expand(L_text, 3)
        if refs:
            position_ids = torch.zeros(B, L, 3, dtype=torch.long, device=device)
            position_ids[:, :L_text] = text_pos
            position_ids[:, L_cond:] = image_pos
            text_lengths = text_valid.sum(dim=1).tolist()
            grids = ref_grids.tolist()
            for i in range(B):
                n = int(counts[i])
                position_ids[i, L_text:L_text + n] = reference_position_ids(
                    [tuple(g) for g in grids[i] if g[0] * g[1]], text_lengths[i]).to(device)
            flat = position_ids.reshape(B * L, 3).transpose(0, 1)
        else:
            flat = torch.cat([text_pos, image_pos], dim=0).transpose(0, 1)
        freqs_cis = precompute_freqs_cis(
            self.head_dim, flat, self.rope_theta,
            rope_dims=self.mrope_section, interleaved_mrope=True, device=device,
        )
        # The blocks take one rotation-matrix tensor, as ComfyUI's forward builds it (not the
        # (cos, sin, -sin) tuple precompute_freqs_cis returns).
        freqs_cis = _split_half_rope_matrix(freqs_cis)
        if refs:
            freqs_cis = freqs_cis.reshape(B, L, *freqs_cis.shape[2:])

        # Block-diagonal mask from segment ids: padding is a segment of its own, (B, 1, L, L), True = attend.
        segment_ids = torch.ones(B, L, dtype=torch.long, device=device)
        segment_ids[:, :L_text][~text_valid] = SEQUENCE_PADDING_INDICATOR
        if refs:
            segment_ids[:, L_text:L_cond][~ref_valid] = SEQUENCE_PADDING_INDICATOR
        attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)

        # The mask travels as bool (no gradient, half the memory); every TransformerLayer turns it into the additive
        # float mask. A float constant in the tuple would reach a stage's backward without a graph (pipeline_stages > 1).
        freqs_cis.requires_grad_(True)

        sizes = torch.tensor([L_cond, gh, gw], device=h.device)

        return make_contiguous(h, attn_mask, adaln_input, sizes, freqs_cis)


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        h, attn_mask, adaln_input, sizes, freqs_cis = inputs

        self.offloader.wait_for_block(self.block_idx)
        additive_mask = attn_mask
        if attn_mask.dtype == torch.bool:
            additive_mask = torch.zeros_like(attn_mask, dtype=h.dtype).masked_fill_(~attn_mask, -torch.finfo(h.dtype).max)
        h = self.layer(h, additive_mask, freqs_cis, adaln_input)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(h, attn_mask, adaln_input, sizes, freqs_cis)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    def forward(self, inputs):
        h, attn_mask, adaln_input, sizes, freqs_cis = inputs
        out = self.final_layer(h, adaln_input)
        L_cond, gh, gw = sizes
        out = -self._tokens_to_img(out[:, L_cond:], gh, gw)
        return out


class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        x_chunk, timesteps, context, attn_mask = inputs
        out = self.model(x_chunk, timesteps, context=context, attention_mask=attn_mask)
        return out


# class NativeWrapper(nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model
#         self.ae_channels = 32
#         self.patch_size = 2

#     def forward(self, inputs):
#         x, timesteps, context, attn_mask = inputs
#         bs, c, gh, gw = x.shape
#         L_text = context.shape[1]

#         img_features, llm_features, position_ids, segment_ids, indicator = self._build_inputs(x, context, attn_mask)
#         t = 1 - timesteps

#         # for item in (llm_features, img_features, t, position_ids, segment_ids, indicator):
#         #     print(item.shape, item.dtype)
#         # quit()
#         out = -self.model(llm_features, img_features, t, position_ids, segment_ids, indicator)
#         return self._tokens_to_img(out[:, L_text:], gh, gw)

#     def _img_to_tokens(self, x):
#         B, C, gh, gw = x.shape
#         x = x.view(B, self.ae_channels, self.patch_size, self.patch_size, gh, gw)
#         x = x.permute(0, 4, 5, 2, 3, 1)  # (B, gh, gw, pi, pj, c)
#         return x.reshape(B, gh * gw, C)

#     def _tokens_to_img(self, tokens, gh, gw):
#         B = tokens.shape[0]
#         C = tokens.shape[-1]
#         x = tokens.reshape(B, gh, gw, self.patch_size, self.patch_size, self.ae_channels)
#         x = x.permute(0, 5, 3, 4, 1, 2)  # (B, c, pi, pj, gh, gw)
#         return x.reshape(B, C, gh, gw)

#     def _build_inputs(self, x, context, attn_mask):
#         batch_size, c, grid_h, grid_w = x.shape
#         device = x.device
#         num_image_tokens = grid_h * grid_w

#         max_text_tokens = context.shape[1]
#         total_seq_len = max_text_tokens + num_image_tokens

#         # Image position ids (t=0, h, w) offset to keep them disjoint from text positions.
#         h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
#         w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
#         t_idx = torch.zeros_like(h_idx)
#         image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

#         position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long, device=device)

#         segment_ids = torch.full(
#             (batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long, device=device
#         )
#         indicator = torch.zeros(batch_size, total_seq_len, dtype=torch.long, device=device)
#         llm_features = torch.zeros(batch_size, total_seq_len, context.shape[-1], dtype=context.dtype, device=device)
#         img_features = torch.zeros(batch_size, total_seq_len, c, dtype=x.dtype, device=device)
#         x = self._img_to_tokens(x)

#         for b, (img_feat, txt_feat) in enumerate(zip(x, context)):
#             num_text = attn_mask[b].sum().item() if attn_mask is not None else max_text_tokens
#             pad_len = max_text_tokens - num_text
#             total_unpadded = num_text + num_image_tokens

#             # Layout: [pad_len zeros] [text tokens] [image tokens]
#             offset = pad_len
#             # Image token slots stay at 0.

#             text_pos = torch.arange(num_text)
#             text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
#             position_ids[b, offset : offset + num_text] = text_pos_3d
#             position_ids[b, offset + num_text :] = image_pos

#             indicator[b, offset : offset + num_text] = LLM_TOKEN_INDICATOR
#             indicator[b, offset + num_text :] = OUTPUT_IMAGE_INDICATOR

#             # Segment id 1 for the (text+image) sample, padding stays at 0.
#             segment_ids[b, offset : offset + total_unpadded] = 1

#             llm_features[b, offset : offset + num_text] = txt_feat[:num_text]
#             img_features[b, offset + num_text :] = img_feat

#         return img_features, llm_features, position_ids, segment_ids, indicator
